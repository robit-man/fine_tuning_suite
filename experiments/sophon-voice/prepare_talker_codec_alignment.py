"""Join native Talker captures with human codec targets on exact transcripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from hift_reference_oracle import sha256, verify


def emitted_codes(talker_frames):
    width = talker_frames * 4
    return width - width // 26


def minimum_talker_frames(codes):
    if codes <= 0:
        raise ValueError("the target must contain speech codes")
    frames = (26 * (codes - 1)) // 100 + 1
    if not emitted_codes(frames - 1) < codes <= emitted_codes(frames):
        raise AssertionError("released code cadence changed")
    return frames


def read_feature_index(frontend, split):
    rows = [json.loads(line) for line in (frontend / f"{split}.jsonl").read_text().splitlines()]
    if len({row["id"] for row in rows}) != len(rows) or any(row["split"] != split for row in rows):
        raise ValueError("duplicate recording or mixed splits in frontend feature index")
    return {row["id"]: row for row in rows}


def load_human_targets(frontend, links, split):
    from safetensors import safe_open

    cache = json.loads((frontend / "summary.json").read_bytes())
    if cache["contract_sha256"] != sha256(frontend / "contract.json"):
        raise ValueError("frontend contract changed")
    if not links or len({link["id"] for link in links}) != len(links) or len({link["source_id"] for link in links}) != len(links):
        raise ValueError("alignment needs distinct capture and recording IDs")
    features = read_feature_index(frontend, split)
    if split == "train":
        held_out = {row["speaker_id"] for row in read_feature_index(frontend, "dev").values()}
        if held_out.intersection(row["speaker_id"] for row in features.values()):
            raise ValueError("training feature index overlaps development speakers")
    result = []
    verified_enrollments = set()
    for link in links:
        target = features[link["source_id"]]
        if (link.get("split", "dev") != split or target["wav_sha256"] != link["human_wav_sha256"]
                or target["speaker_id"] != link["speaker"] or "rejected" in target):
            raise ValueError(f"matched human alignment source changed: {link['id']}")
        feature_file = frontend / target["feature_file"]
        verify(feature_file, target["feature_sha256"])
        with safe_open(feature_file, framework="np") as tensors:
            code_shape = tensors.get_slice("speech_token").get_shape()
        if code_shape != [1, target["codes"]]:
            raise ValueError("matched human codes no longer have their pinned shape")
        count = minimum_talker_frames(target["codes"])
        row = {"id": link["id"], "human_recording": target["id"], "speaker": target["speaker_id"],
               "human_features": str(feature_file.resolve()), "human_features_sha256": target["feature_sha256"],
               "target_frames": count, "target_codes": target["codes"],
               "unused_final_codes": emitted_codes(count) - target["codes"], "human_audio_seconds": target["seconds"]}
        if split == "train":
            enrollment = link["enrollment"]
            if (len(enrollment) != 3 or len(set(enrollment)) != 3 or target["id"] in enrollment
                    or target["session_id"] != link["target_chapter"]
                    or link["target_chapter"] == link["enrollment_chapter"]):
                raise ValueError("training requires three distinct references from a separate chapter")
            sources = [features[identifier] for identifier in enrollment]
            if any(ref["speaker_id"] != target["speaker_id"] or ref["session_id"] != link["enrollment_chapter"]
                   or "rejected" in ref for ref in sources):
                raise ValueError("training enrollment does not match the pinned speaker and chapter")
            for ref in sources:
                if ref["id"] not in verified_enrollments:
                    verify(frontend / ref["feature_file"], ref["feature_sha256"])
                    verified_enrollments.add(ref["id"])
            row["enrollment"] = enrollment
        result.append(row)
    return result, cache["contract_sha256"]


def duration_aligned_cursors(clock, native_frames, target_frames):
    """Map native pre-frame cursors onto the same time grid as the resized seed."""
    ids, cursors = clock["token_ids"], clock["pre_step_cursors"]
    context, register = clock["text_context_length"], clock["register"]
    if (not ids or any(type(value) is not int or value < 0 for value in ids)
            or type(context) is not int or context < 0 or type(register) is not int or register < 0
            or native_frames < 1 or len(cursors) != native_frames or target_frames < 1
            or any(type(cursor) is not int or not 0 <= cursor < len(ids) for cursor in cursors)
            or any(before > after for before, after in zip(cursors, cursors[1:]))):
        raise ValueError("invalid captured Talker text alignment")
    # Nearest input frame under the endpoint-preserving linear resampling grid.
    extent = max(1, target_frames - 1)
    indices = [(2 * index * (native_frames - 1) + extent) // (2 * extent) for index in range(target_frames)]
    return {**clock, "duration_aligned_cursors": [cursors[index] for index in indices]}


def join_capture(capture, links, targets, *, require_cursors):
    from safetensors import safe_open

    native = json.loads((capture / "summary.json").read_bytes())
    if (native["planned"] != native["completed"] or native["completed"] != len(links)
            or native["replay_exact"] != native["completed"]):
        raise ValueError("alignment needs a complete exact native waveform replay")
    by_id = {row["id"]: row for row in native["rows"]}
    if len(by_id) != len(native["rows"]) or by_id.keys() != {row["id"] for row in targets}:
        raise ValueError("capture and requested alignment IDs differ")
    result = []
    for link, target in zip(links, targets, strict=True):
        seed = by_id[link["id"]]
        if seed["text_sha256"] != link["words_sha256"] or not seed["native_replay_exact"]:
            raise ValueError("matched native alignment transcript or replay changed")
        seed_file = capture / f"{seed['id']}.safetensors"
        verify(seed_file, seed["latent_sha256"])
        with safe_open(seed_file, framework="np") as tensors:
            seed_shape = tensors.get_slice("frames").get_shape()
        if seed_shape != seed["latent_shape"] or seed_shape[1:] != [5120] or seed_shape[0] < 1:
            raise ValueError("matched native frames no longer have their pinned shape")
        row = {**target, "native_latent_file": str(seed_file.resolve()), "native_latent_sha256": seed["latent_sha256"],
               "native_frames": seed_shape[0], "native_audio_seconds": seed["audio_seconds"]}
        clock = seed.get("text_alignment")
        if require_cursors and clock is None:
            raise ValueError("training pairs need exact pre-step native text cursors")
        if clock is not None:
            row["text_alignment"] = duration_aligned_cursors(clock, seed_shape[0], target["target_frames"])
        result.append(row)
    return result


def prepare(args):
    links = json.loads(args.links.read_bytes())
    targets, contract = load_human_targets(args.frontend, links, args.split)
    report = {"speakers": len({row["speaker"] for row in targets}), "links_sha256": sha256(args.links),
              "frontend_contract_sha256": contract,
              f"frontend_{args.split}_sha256": sha256(args.frontend / f"{args.split}.jsonl")}
    if args.capture is None:
        result, filename = targets, "human-targets.json"
        report.update(scope="verified human code targets before native capture", verified_utterances=len(targets))
    else:
        result = join_capture(args.capture, links, targets, require_cursors=args.split == "train")
        filename = "pairs.json"
        report.update(scope="exact transcript, paired native initialization and human code timing",
                      paired_utterances=len(result), median_native_frames=median(row["native_frames"] for row in result),
                      capture_summary_sha256=sha256(args.capture / "summary.json"))
        if args.split == "train":
            report["cursor_alignment"] = "native pre-step cursor on duration-resampled seed grid"
            report["capture_source_sha256"] = sha256(args.capture / "source.json")
    report.update(median_human_target_frames=median(row["target_frames"] for row in result),
                  max_unused_final_codes=max(row["unused_final_codes"] for row in result))
    args.out.mkdir(mode=0o700)
    (args.out / filename).write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("links", "frontend", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path)
    source.add_argument("--verify-human-only", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
