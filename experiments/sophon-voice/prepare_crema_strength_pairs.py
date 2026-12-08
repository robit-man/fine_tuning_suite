"""Curate actor-disjoint, human-rated research pairs from the matched CREMA-D takes."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import io
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from prepare_nonverbal_breath_review import verify_snapshot


MIN_EXPECTED_VOTES = 5
MIN_AGREEMENT = .55
MIN_RANK_PROBABILITY = .65
MIN_LEVEL_GAP = 12
LEVEL_ORDER = {"LO": 0, "MD": 1, "HI": 2}


def voice_ballots(path):
    observations = defaultdict(dict)
    counts = Counter()
    valid_emotions = frozenset("ADFHNS")
    with path.open(newline="") as stream:
        for response in csv.DictReader(stream):
            if response["queryType"] != "1":
                continue
            counts["audio_only_responses"] += 1
            emotion, strength = response["respEmo"], response["respLevel"]
            if emotion not in valid_emotions or not strength.isdecimal() or not 0 <= int(strength) <= 100:
                counts["invalid_audio_only_responses"] += 1
                continue
            clip = response["clipName"]
            listener = response["localid"]
            choice = emotion, int(strength)
            ballots = observations[clip]
            if listener in ballots and ballots[listener] != choice:
                ballots[listener] = None
                counts["conflicting_listener_repeats"] += 1
            else:
                ballots[listener] = choice
    return {clip: [choice for choice in choices.values() if choice is not None]
            for clip, choices in observations.items()}, counts


def prompt_summary(record, rated):
    name = Path(record["source_file"]).stem
    ballots = rated[name]
    expected = record["emotion_code"][0]
    levels = [level for emotion, level in ballots if emotion == expected]
    return {"id": name, "votes": len(ballots), "emotion_votes": dict(Counter(vote[0] for vote in ballots)),
            "expected_emotion_levels": levels, "expected_emotion_agreement": len(levels) / len(ballots)}


def classify_pair(a, b):
    levels_a = a["expected_emotion_levels"]
    levels_b = b["expected_emotion_levels"]
    if (min(len(levels_a), len(levels_b)) < MIN_EXPECTED_VOTES
            or min(a["expected_emotion_agreement"], b["expected_emotion_agreement"]) < MIN_AGREEMENT):
        return {"status": "insufficient_expected_emotion_votes"}
    diff = np.asarray(levels_b)[:, None] - np.asarray(levels_a)[None, :]
    probability = float(np.mean(diff > 0) + .5 * np.mean(diff == 0))
    gap = float(np.mean(levels_b) - np.mean(levels_a))
    evidence = {"status": "uncertain_order", "mean_level_delta_points": gap, "probability_b_stronger": probability}
    if max(probability, 1 - probability) >= MIN_RANK_PROBABILITY and abs(gap) >= MIN_LEVEL_GAP:
        if (probability > .5) == (gap > 0):
            evidence.update(status="directed", stronger=b["id"] if gap > 0 else a["id"])
    return evidence


def actor_split(actor):
    bucket, *_ = sha256(f"crema-strength-v1:{actor}".encode()).digest()
    return "train" if bucket < 179 else "validation" if bucket < 218 else "test"


def stage_audio(root, snapshot, wanted, out):
    by_shard = defaultdict(dict)
    for file, entry in wanted.items():
        shard, index = entry["shard"], entry["row"]
        if index in by_shard[shard]:
            raise ValueError("two CREMA-D IDs claim the same source row")
        by_shard[shard][index] = (file, entry)
    available = {file["path"] for file in snapshot["files"]}
    if not set(by_shard) <= available:
        raise ValueError("CREMA-D audio rows are outside the verified snapshot")
    audio = {}
    columns = ["audio", "actor_id", "sentence_code", "emotion_code", "intensity_code"]
    for shard, assignments in sorted(by_shard.items()):
        first = 0
        reader = pq.ParquetFile(root / shard)
        for batch in reader.iter_batches(columns=columns, batch_size=64):
            last = first + batch.num_rows
            for index in range(first, last):
                if index not in assignments:
                    continue
                name, expected = assignments[index]
                row = batch.slice(index - first, 1).to_pylist()[0]
                if any(str(row[key]) != str(expected[key]) for key in columns if key != "audio"):
                    raise ValueError(f"CREMA-D audio metadata changed: {name}")
                wav = row["audio"]["bytes"]
                fmt = soundfile.info(io.BytesIO(wav))
                if fmt.format != "WAV" or fmt.channels != 1 or not fmt.frames:
                    raise ValueError(f"expected original mono WAV bytes for {name}")
                relative = f"audio/{name}.wav"
                with (out / relative).open("xb") as stream:
                    stream.write(wav)
                audio[name] = {"file": relative, "sha256": sha256(wav).hexdigest(), "source_shard": shard,
                               "source_row": index, "sample_rate_hz": fmt.samplerate, "samples": fmt.frames}
            first = last
    if set(audio) != set(wanted):
        raise ValueError("not all admitted CREMA-D pairs were staged")
    return audio


def run(args):
    source = read_pinned(args.publisher / "receipt.json", args.publisher_sha256)
    public = next(item for item in source["files"] if item["file"] == "finishedResponses.csv")
    ratings = args.publisher / public["file"]
    if (source["repository"] != "CheyneyComputerScience/CREMA-D" or digest(ratings) != public["sha256"]
            or digest(args.triplets) != args.triplets_sha256):
        raise ValueError("publisher ratings or matched recording inventory changed")
    snapshot = read_pinned(args.snapshots, args.snapshots_sha256)["crema-d"]
    verify_snapshot(args.dataset, snapshot)
    ballots, counted = voice_ballots(ratings)
    pairs, wanted = [], {}
    for line in args.triplets.read_text().splitlines():
        triple = json.loads(line)
        records = triple["ordinal_records"]
        if (len(records) != 3 or [row["intensity_code"] for row in records] != list(LEVEL_ORDER)
                or any(row["actor_id"] != triple["actor_group"] or row["emotion_code"] != triple["emotion"]
                       or row["sentence_code"] != triple["sentence_code"] for row in records)):
            raise ValueError("ratings require complete matched actor, prompt, and emotion triplets")
        judgments = [prompt_summary(item, ballots) for item in records]
        for i, j in combinations(range(len(records)), 2):
            a, b = judgments[i], judgments[j]
            result = classify_pair(a, b)
            actor = triple["actor_group"]
            if result["status"] == "directed":
                wanted[a["id"]], wanted[b["id"]] = records[i], records[j]
                result["follows_prompt_order"] = result["stronger"] == b["id"]
            pairs.append({"a": a, "b": b, "actor": actor, "emotion": triple["emotion"],
                          "sentence": records[i]["sentence"], "fold": actor_split(actor), **result})
    if not wanted:
        raise ValueError("no paired listener evidence met the admission checks")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    audio = stage_audio(args.dataset, snapshot, wanted, args.out)
    write_json(args.out / "pairs.json", {
        "scope": "Research-only controlled listener rankings on matched prompts. Staged audio is unchanged.",
        "provider_revision": source["revision"], "publisher_sha256": args.publisher_sha256,
        "ratings_sha256": public["sha256"], "audio_snapshot": snapshot["revision"],
        "snapshots_sha256": args.snapshots_sha256, "triplets_sha256": args.triplets_sha256,
        "listener_counts": counted, "thresholds": {"min_votes_for_expected_emotion": MIN_EXPECTED_VOTES,
            "min_expected_emotion_agreement": MIN_AGREEMENT, "minimum_rank_probability": MIN_RANK_PROBABILITY,
            "minimum_mean_level_gap_points": MIN_LEVEL_GAP},
        "actor_fold_rule": "SHA256 namespace crema-strength-v1 first byte, cutpoints 179 and 218",
        "pairs": pairs, "audio": audio,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("publisher", "snapshots", "triplets"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
