"""Extract training speech codes from original-level synthetic audio without speaker enrollment."""

import json
import os
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile
from audit_opening_breath import digest, words, write_json


def weighted_openings(rows):
    """Equalize speakers, then script families, then variants of one family."""
    pool = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["eligible"]:
            pool[row["speaker"]][row["family"]].append(row["codes"][0])
    if len(pool) < 2:
        raise ValueError("Opening targets require at least two speakers")
    weights = Counter()
    for families in pool.values():
        for tokens in families.values():
            for token in tokens:
                weights[token] += 1 / (len(pool) * len(families) * len(tokens))
    return [{"code": int(k), "weight": v} for k, v in sorted(weights.items())]


def run(args):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use the CPU tokenizer")
    import onnxruntime as ort
    import torch
    from torchaudio.functional import resample
    from vllm_omni.model_executor.models.cosyvoice3.utils import log_mel_spectrogram

    root = args.corpus
    manifest = root / "CONTENTS.sha256"
    if digest(manifest) != args.manifest_sha256 or digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("Unexpected archive or tokenizer")
    pins = {name: pin for pin, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    for name in ("paired.jsonl", "delivery.jsonl"):
        if digest(root / name) != pins[name]:
            raise ValueError("Changed provider labels")
    providers = {}
    for line in (root / "paired.jsonl").read_text().splitlines():
        take = json.loads(line)["provider"]
        if take != providers.setdefault(take["sha256"], take):
            raise ValueError("Conflicting labels for the same sound")
    torch.set_num_threads(2)
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    model = ort.InferenceSession(str(args.tokenizer), sess_options=config, providers=["CPUExecutionProvider"])
    features, lengths = model.get_inputs()
    records = []
    total = len(providers)
    for line in (root / "delivery.jsonl").read_text().splitlines():
        take = json.loads(line)
        row = providers.pop(take["sha256"])
        path = root / row["file"]
        if (
            not path.resolve().is_relative_to(root.resolve())
            or row["split"] != "train"
            or not row["synthetic"]
            or take["id"] != row["id"]
            or row["sha256"] != pins[row["file"]]
            or digest(path) != row["sha256"]
        ):
            raise ValueError("Unverified provider recording")
        pcm, rate = soundfile.read(path, dtype="float32")
        if rate != 24000 or pcm.shape != (row["samples"],) or len(pcm) < 960:
            raise ValueError("Expected original mono 24 kHz")
        mel = log_mel_spectrogram(resample(torch.from_numpy(pcm)[None], rate, 16000), n_mels=128)
        codes = model.run(None, {features.name: mel.numpy(), lengths.name: np.array([mel.shape[2]], np.int32)})[
            0
        ].reshape(-1)
        if not len(codes) or codes.min() < 0 or codes.max() >= 6561 or abs(len(codes) * 960 - len(pcm)) > 1920:
            raise ValueError("Unexpected speech code clock")
        level = float(10 * np.log10(max(1e-18, float(np.mean(pcm[:960] ** 2)))))
        first = row["words"][0]["alignment"]
        reasons = []
        if not row["lexical_exact_both"]:
            reasons.append("transcript")
        # Whisper includes the leading silence in its first word. Require the
        # intersection of the two clocks, then check every 5 ms of the PCM.
        if not first or first["start_s"] < 0.04:
            reasons.append("early_or_missing_word")
        peak_bin_dbfs = float(
            10 * np.log10(max(1e-18, float(np.max(np.mean(pcm[:960].reshape(8, 120) ** 2, axis=1)))))
        )
        if peak_bin_dbfs > -50:
            reasons.append("active_start")
        records.append(
            {
                "id": row["id"],
                "family": row["script_family"],
                "speaker": row["speaker"],
                "sha256": row["sha256"],
                "text": words(row["text"]),
                "split": "train",
                "start_dbfs": level,
                "peak_bin_dbfs": peak_bin_dbfs,
                "first_word": first,
                "codes": codes.tolist(),
                "eligible": not reasons,
                "excluded": reasons,
            }
        )
        print(f"{len(records)}/{total} {row['id']} first code {codes[0]} {level:.1f} dBFS {reasons}", flush=True)
    if providers:
        raise ValueError("Missing annotated takes")
    write_json(
        args.out,
        {
            "manifest_sha256": args.manifest_sha256,
            "tokenizer_sha256": args.tokenizer_sha256,
            "scope": "40 ms speech codes only. Keep every recording out of independent evaluation.",
            "rows": records,
            "distribution": weighted_openings(records),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("corpus", "tokenizer", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest-sha256", "tokenizer-sha256"):
        cli.add_argument("--" + key, required=True)
    run(cli.parse_args())
