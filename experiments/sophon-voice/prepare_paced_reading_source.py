"""Prepare an original long-reading pacing diagnostic for the existing word clocks."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import wave

from audit_opening_breath import digest, read_pinned, write_json
from prepare_native_segment_pause import boundary_positions, stock_router
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import transcript_digest


PACED = ("fast", "quick", "slow", "whispered")


def quiet_takes(metadata):
    seen = set()
    for line in metadata.read_text().splitlines():
        row = json.loads(line)
        name = row["id"]
        if not re.fullmatch("[0-9a-f]{4}", name) or name in seen or row["audio"] != f"audio/{name}.wav":
            raise ValueError(f"Invalid or duplicate recording ID {name}")
        seen.add(name)
        notes = row.get("annotations")
        if (notes and notes.get("pace") in ("normal", *PACED) and notes.get("background_noise") == "none"
                and notes.get("mic_distance") == "normal" and not notes.get("notes")):
            if not re.fullmatch(r"[a-z0-9_]+\.txt", row["sample_file"]):
                raise ValueError("Invalid original sample filename")
            yield row


def nearest_pairs(rows):
    by_script = defaultdict(list)
    for row in rows:
        by_script[row["sample_file"]].append(row)
    for takes in by_script.values():
        neutral = [row for row in takes if row["annotations"]["pace"] == "normal"]
        if not neutral:
            continue
        for take in takes:
            if take["annotations"]["pace"] == "normal":
                continue
            recorded = datetime.strptime(take["recorded_at"], "%Y%m%d_%H%M%S")
            control = min(neutral, key=lambda row: (abs(datetime.strptime(row["recorded_at"], "%Y%m%d_%H%M%S")
                                                       - recorded), row["id"]))
            yield control, take


def prepare(args):
    manifest = read_pinned(args.registration, args.registration_sha256)
    base = args.registration.parent
    metadata = base / "metadata.jsonl"
    if digest(metadata) != manifest["metadata_sha256"]:
        raise ValueError("The original recording metadata changed")
    split = stock_router(args.router)
    review, pairs, registered = [], [], {}
    for neutral, directed in nearest_pairs(quiet_takes(metadata)):
        text_file = neutral["sample_file"]
        source = base / "transcripts" / text_file
        if digest(source) != manifest["transcripts"][text_file]:
            raise ValueError("The original reading text changed")
        text = " ".join(source.read_text().split())
        validate_speech_text(text)
        script = transcript_digest(text)
        boundaries = boundary_positions(split(text))
        if len(boundaries) < 2 or script in manifest["excluded_scripts"]:
            continue
        for row in (neutral, directed):
            name = row["id"]
            if name in registered:
                continue
            path = base / row["audio"]
            sha = digest(path)
            if sha != manifest["audio"][name] or sha in registered.values():
                raise ValueError("Original recording changed or has duplicate audio")
            with wave.open(str(path), "rb") as handle:
                if (handle.getnchannels(), handle.getframerate(), handle.getsampwidth()) != (1, 16000, 2):
                    raise ValueError("Expected original 16 kHz mono PCM")
                seconds = handle.getnframes() / handle.getframerate()
            if abs(seconds - row["duration_seconds"]) > .05:
                raise ValueError("Original duration does not match stated duration")
            review.append({"parent": name, "speaker": manifest["reader"], "annotation": text,
                           "seconds": seconds, "review_stratum": row["annotations"]["pace"],
                           "playback": {"file": row["audio"], "sha256": sha}})
            registered[name] = sha
        pairs.append({"neutral": neutral["id"], "directed": directed["id"], "style": directed["annotations"]["pace"],
                      "speaker": manifest["reader"], "split": "source-diagnostic",
                      "script_sha256": script, "boundaries": boundaries})
    if not pairs or set(registered) != set(manifest["audio"]):
        raise ValueError("The admitted long-reading inventory differs from the preregistered recordings")
    write_json(args.out, {"audio_origin": "Publisher original PCM", "registration_sha256": args.registration_sha256,
                          "review": review, "pairs": pairs})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())
