"""Join Prism scene prefill evidence across copied and cached model assets."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


_COMPARABLE = ("panel_sha256", "video_source", "video_frame_size", "layerwise_projector_sha256", "vision_tensors")
_FIELDS = ("tokens", "slots", "embedding_sha256", "input_ids_sha256", "layerwise_sha256", "position_sha256")


def read_receipt(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        return json.load(stream), digest


def compare(reference, candidate):
    left, ref_digest = read_receipt(reference)
    right, cand_digest = read_receipt(candidate)
    for field in _COMPARABLE:
        if left[field] != right[field]:
            raise ValueError(f"prefill receipts disagree on fixture or native layout: {field}")
    if left["episodes"].keys() != right["episodes"].keys():
        raise ValueError("prefill receipts contain different scene cohorts")
    turns = []
    for episode, reference_turns in left["episodes"].items():
        for index, (before, after) in enumerate(zip(reference_turns, right["episodes"][episode], strict=True), 1):
            if before["slots"].keys() != after["slots"].keys():
                raise ValueError(f"missing modality slots in {episode}, turn {index}")
            turns.append({
                "episode": episode, "turn": index,
                "changed_fields": [field for field in _FIELDS if before[field] != after[field]],
                "changed_slots": [name for name in before["slots"] if before["slots"][name] != after["slots"][name]],
            })
    if not turns:
        raise ValueError("prefill receipts are empty")
    return {
        "scope": "Registered native scene prefill, including planned blanks and scripted previous replies.",
        "refs": {"reference": ref_digest, "candidate": cand_digest}, "panel_sha256": left["panel_sha256"],
        "exact_turns": sum(not row["changed_fields"] for row in turns), "total_turns": len(turns), "turns": turns,
        "cuda_peak_reserved_mib": {"reference": left["peak_reserved_mib"], "candidate": right["peak_reserved_mib"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))


if __name__ == "__main__":
    main()
