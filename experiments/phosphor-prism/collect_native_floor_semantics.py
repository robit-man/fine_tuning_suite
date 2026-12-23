"""Collect native original Sophon semantic floor representations on annotated training audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import wave

import numpy as np

from collect_duplexjev_turn_teacher import distribution, load_teacher


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "model", "upstream-finetune", "output", "ready"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("original semantic teacher requires the exact broker GPU scope")
    from training_suite.sophon_native_server import configure_scoped_cuda

    configure_scoped_cuda(args.memory_mib - 512)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    rows = [row for row in rows if row.get("objective") == "native_floor_decision"
            and row["split"] in {"train", "validation"} and row.get("floor_label") != "teacher_only"]
    if not rows or len({row["source_pcm_sha256"] for row in rows}) != len(rows):
        raise ValueError("semantic collection requires unique annotated original PCM")
    if {row["group"] for row in rows if row["split"] == "train"} & {row["group"] for row in rows if row["split"] == "validation"}:
        raise ValueError("floor semantic training and calibration meetings overlap")
    args.output.mkdir(parents=True, exist_ok=True)
    features = args.output / "features"
    features.mkdir(exist_ok=True)
    identity = {"manifest_sha256": digest(args.manifest), "model_config_sha256": digest(args.model / "config.json"),
                "model_index_sha256": digest(args.model / "model.safetensors.index.json"),
                "upstream": str(args.upstream_finetune.resolve()), "gpu": args.gpu, "rows": len(rows)}
    if identity["model_config_sha256"] != "b18b42e4dbc24ac574bcc81762b2c2f42eefeb0de6acebdb03dbeff4fe4c1685" or (
            identity["model_index_sha256"] != "d5081e7d6d7e41c1517bf52856139280dee90399ace0dcbe4fe62cb99f6a3f12"):
        raise ValueError("original native teacher identity differs from registered receipts")
    (args.output / "provenance.json").write_text(json.dumps(identity, indent=2) + "\n")
    model, processor = load_teacher(args.model, args.upstream_finetune, threads=4, device="cuda:0")
    args.ready.write_text("original semantic teacher resident\n")
    with (args.output / "cases.jsonl").open("x", buffering=1) as log:
        for done, row in enumerate(rows, 1):
            audio = Path(row["audio"])
            if digest(audio) != row["audio_sha256"]:
                raise ValueError(f"registered waveform changed: {row['id']}")
            with wave.open(str(audio), "rb") as stream:
                if stream.getparams()[:3] != (1, 2, 16000):
                    raise ValueError("semantic floor input must be mono 16 kHz PCM16")
                pcm = stream.readframes(stream.getnframes())
            if hashlib.sha256(pcm).hexdigest() != row["source_pcm_sha256"]:
                raise ValueError("original causal PCM identity changed")
            captured = []
            probabilities, tokens, _, _ = distribution(model, processor, pcm, semantic_capture=captured)
            if len(captured) != 1 or captured[0].ndim != 1 or not np.isfinite(captured[0]).all():
                raise RuntimeError("native language head did not expose one finite semantic representation")
            path = features / (row["id"] + ".npy")
            np.save(path, captured[0], allow_pickle=False)
            receipt = {"id": row["id"], "split": row["split"], "group": row["group"],
                       "floor_event_id": row["floor_event_id"], "floor_label": row["floor_label"],
                       "checkpoint_delay_ms": row.get("checkpoint_delay_ms"), "audio_sha256": row["audio_sha256"],
                       "feature_file": path.name, "feature_sha256": digest(path), "hidden_width": len(captured[0]),
                       "original_teacher_probabilities": probabilities, "audio_tokens": tokens,
                       "archived_probability_max_error": max(abs(probabilities[key] - row["teacher_probabilities"][key])
                                                             for key in probabilities)}
            log.write(json.dumps(receipt) + "\n")
            print(json.dumps({"done": done, "total": len(rows), "id": row["id"],
                              "probability_error": receipt["archived_probability_max_error"]}), flush=True)


if __name__ == "__main__":
    main()
