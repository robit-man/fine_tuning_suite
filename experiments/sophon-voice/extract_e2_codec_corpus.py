"""Cache licensed human speech codes, measured mels and speaker enrollment features."""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from hift_reference_oracle import SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.data import validate_manifest


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args):
    import torch
    from safetensors.torch import save_file

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("the pinned ONNX frontend runs on an explicitly scoped CPU process")
    torch.set_num_threads(args.threads)
    source = args.upstream / "e2e/plugin/sophon_realtime/clone.py"
    revision = subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != args.upstream_revision:
        raise ValueError("native codec frontend checkout changed")
    for file, digest in ((args.corpus, args.corpus_sha256), (source, args.source_sha256),
                         (args.frontend / "campplus.onnx", args.speaker_sha256),
                         (args.frontend / "speech_tokenizer_v3.onnx", args.codec_sha256)):
        verify(file, digest)
    admission = validate_manifest(args.corpus, lane=args.lane, held_out=args.holdout)
    os.environ["SOPHON_MAX_REF_SECONDS"] = "12"
    spec = importlib.util.spec_from_file_location("audited_sophon_clone", source)
    clone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clone)
    root = args.corpus.resolve().parent
    rows = json.loads(args.corpus.read_bytes())["samples"]
    selected = sorted((row for row in rows if 2 * SAMPLE_RATE <= row["audio"]["frames"] <= 12 * SAMPLE_RATE),
                      key=lambda row: (row["split"], row["audio"]["sha256"]))
    if not selected:
        raise ValueError("the admitted corpus has no full clips inside the frontend duration bounds")

    output = args.out
    output.mkdir(mode=0o700, exist_ok=args.resume)
    feature_root = output / "features"
    records = output / "records"
    feature_root.mkdir(mode=0o700, exist_ok=True)
    records.mkdir(mode=0o700, exist_ok=True)
    contract = {"scope": "released frontend speech codes, measured prompt mels and speaker vectors",
                "upstream_revision": revision, "source_sha256": args.source_sha256, "codec_sha256": args.codec_sha256,
                "speaker_sha256": args.speaker_sha256, "extractor_sha256": sha256(Path(__file__)),
                "provider": "CPUExecutionProvider", "admission": admission, "source": str(args.corpus.resolve()),
                "seconds_per_code": .04, "tools": {name: importlib.metadata.version(name)
                                                     for name in ("torch", "torchaudio", "onnxruntime", "vllm-omni")}}
    meta = output / "contract.json"
    if args.resume:
        if json.loads(meta.read_bytes()) != contract:
            raise ValueError("resume requires the original frontend, corpus and extraction contract")
    else:
        write_json(meta, contract)

    counts, rejected = Counter(), Counter()
    for index, row in enumerate(selected, 1):
        digest = row["audio"]["sha256"]
        out = feature_root / f"{digest}.safetensors"
        receipt_path = records / f"{digest}.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_bytes())
            if (receipt["id"], receipt["split"], receipt["wav_sha256"]) != (row["id"], row["split"], digest):
                raise ValueError("resumed feature receipt no longer identifies its verified input")
            if "feature_sha256" in receipt:
                verify(out, receipt["feature_sha256"])
        else:
            path = (root / row["audio"]["path"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError("codec source escapes its validated corpus")
            verify(path, digest)
            features = clone.from_clip(str(path), str(args.frontend))
            codes, mels, identity = (features[name] for name in ("speech_token", "speech_feat", "embedding"))
            frames = codes.shape[1]
            if (codes.shape != (1, frames) or codes.dtype != torch.int32 or not frames or codes.min() < 0 or codes.max() >= 6561
                    or mels.shape != (1, frames * 2, 80) or identity.shape != (1, 192)
                    or not torch.isfinite(mels).all() or not torch.isfinite(identity).all() or not identity.norm() > 0):
                raise ValueError(f"native frontend layout changed for {row['id']}")
            seconds = row["audio"]["frames"] / SAMPLE_RATE
            receipt = {"id": row["id"], "split": row["split"], "speaker_id": row["speaker_id"],
                       "session_id": row["session_id"], "wav_sha256": digest, "seconds": seconds, "codes": frames}
            if abs(seconds - frames * .04) > .12:
                receipt["rejected"] = "whole-clip timing differs from the source by more than three codec frames"
            else:
                temp = out.with_suffix(".tmp")
                save_file({name: value.contiguous() for name, value in features.items()}, temp,
                          metadata={"wav_sha256": digest, "split": row["split"]})
                temp.replace(out)
                receipt.update(feature_file=f"features/{out.name}", feature_sha256=sha256(out))
            write_json(receipt_path, receipt)
        if "rejected" in receipt:
            rejected[row["split"]] += 1
        else:
            counts[row["split"]] += 1
        if index == 1 or index % 25 == 0 or index == len(selected):
            print(f"{index}/{len(selected)} extracted {dict(counts)}, timing exclusions {dict(rejected)}", flush=True)

    for split in admission["splits"]:
        temporary = output / f"{split}.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            for row in selected:
                if row["split"] == split:
                    record = (records / f"{row['audio']['sha256']}.json").read_bytes()
                    print(json.dumps(json.loads(record), ensure_ascii=False), file=stream)
        temporary.replace(output / f"{split}.jsonl")
    write_json(output / "summary.json", {"features_by_split": dict(counts), "timing_exclusions_by_split": dict(rejected),
                                         "duration_exclusions": len(rows) - len(selected), "contract_sha256": sha256(meta)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "upstream", "frontend", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("corpus-sha256", "upstream-revision", "source-sha256", "speaker-sha256", "codec-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--lane", choices=("deployable", "research-only"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("CPU threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
