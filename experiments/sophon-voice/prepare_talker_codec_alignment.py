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


def prepare(args):
    from safetensors import safe_open

    native = json.loads((args.capture / "summary.json").read_bytes())
    links = json.loads(args.links.read_bytes())
    cache = json.loads((args.frontend / "summary.json").read_bytes())
    if cache["contract_sha256"] != sha256(args.frontend / "contract.json"):
        raise ValueError("frontend contract changed")
    if (native["planned"] != native["completed"] or native["completed"] != len(links)
            or native["replay_exact"] != native["completed"]):
        raise ValueError("alignment needs a complete exact native waveform replay")
    dev = {row["id"]: row for row in map(json.loads, (args.frontend / "dev.jsonl").read_text().splitlines())}
    by_id = {row["id"]: row for row in native["rows"]}
    result = []
    for link in links:
        seed = by_id[link["id"]]
        target = dev[link["source_id"]]
        if (seed["text_sha256"] != link["words_sha256"] or not seed["native_replay_exact"]
                or target["wav_sha256"] != link["human_wav_sha256"] or target["speaker_id"] != link["speaker"]
                or "rejected" in target):
            raise ValueError("matched alignment source or transcript changed")
        seed_file = args.capture / f"{seed['id']}.safetensors"
        feature_file = args.frontend / target["feature_file"]
        verify(seed_file, seed["latent_sha256"])
        verify(feature_file, target["feature_sha256"])
        with safe_open(seed_file, framework="np") as tensors:
            seed_shape = tensors.get_slice("frames").get_shape()
        with safe_open(feature_file, framework="np") as tensors:
            code_shape = tensors.get_slice("speech_token").get_shape()
        if seed_shape != seed["latent_shape"] or seed_shape[1:] != [5120] or code_shape != [1, target["codes"]]:
            raise ValueError("matched alignment tensors no longer have their pinned shapes")
        count = minimum_talker_frames(target["codes"])
        result.append({"id": seed["id"], "human_recording": target["id"], "speaker": target["speaker_id"],
                       "native_latent_file": str(seed_file.resolve()), "native_latent_sha256": seed["latent_sha256"],
                       "human_features": str(feature_file.resolve()), "human_features_sha256": target["feature_sha256"],
                       "native_frames": seed_shape[0], "target_frames": count, "target_codes": target["codes"],
                       "unused_final_codes": emitted_codes(count) - target["codes"],
                       "native_audio_seconds": seed["audio_seconds"], "human_audio_seconds": target["seconds"]})
    args.out.mkdir(mode=0o700)
    (args.out / "pairs.json").write_text(json.dumps(result, indent=2) + "\n")
    report = {"scope": "exact transcript, paired native initialization and human code timing",
              "paired_utterances": len(result), "speakers": len({row["speaker"] for row in result}),
              "median_native_frames": median(row["native_frames"] for row in result),
              "median_human_target_frames": median(row["target_frames"] for row in result),
              "max_unused_final_codes": max(row["unused_final_codes"] for row in result),
              "capture_summary_sha256": sha256(args.capture / "summary.json"), "links_sha256": sha256(args.links),
              "frontend_contract_sha256": cache["contract_sha256"],
              "frontend_dev_sha256": sha256(args.frontend / "dev.jsonl")}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "links", "frontend", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
