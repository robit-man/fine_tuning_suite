"""Check preservation of rated nonverbal contrasts through the frozen native vocoder."""

import argparse
import os
from pathlib import Path

import numpy as np
import soundfile
import torch
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json
from fit_breath_voicing import measure_mel, setup
from hift_reference_oracle import HOP, SAMPLE_RATE


def rms_p90_db(signal):
    windows = signal[:len(signal) // HOP * HOP].reshape(-1, HOP)
    energy = np.mean(windows.astype(np.float64) ** 2, axis=-1)
    return float(10 * np.log10(np.quantile(energy, .9)))


@torch.inference_mode()
def run(args):
    source = read_pinned(args.manifest, args.manifest_sha256)
    allowed = {"anger", "fear"}
    holdout = [row for row in source["contrasts"] if row["status"] == "directed" and row["fold"] != "train"
               and row["emotion"] in allowed]
    cases = {row[key] for row in holdout for key in ("a", "b")}
    records = {row["id"]: row for row in source["samples"] if row["id"] in cases}
    if len(records) != len(cases) or {row["emotion"] for row in holdout} != allowed:
        raise ValueError("vocoder replay requires both registered held-out emotions")
    vocoder, mel = setup(args)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    measured = {}
    for index, (name, item) in enumerate(sorted(records.items())):
        path = args.manifest.parent / item["audio"]
        if digest(path) != item["audio_sha256"]:
            raise ValueError(f"changed rated source clip {name}")
        samples, rate = soundfile.read(path, dtype="float32")
        if samples.ndim != 1 or len(samples) != item["frames"] or rate != item["sample_rate_hz"]:
            raise ValueError(f"unexpected VIVAE waveform geometry {name}")
        waveform = resample(torch.as_tensor(samples, device="cuda")[None], rate, SAMPLE_RATE)
        target = measure_mel(waveform, mel)
        torch.cuda.manual_seed(args.seed + index)
        regenerated, _ = vocoder.inference(target, finalize=True)
        if regenerated.shape != (1, target.shape[-1] * HOP) or not torch.isfinite(regenerated).all():
            raise ValueError("the original vocoder returned invalid PCM")
        out = args.out / f"{name}-hift.wav"
        decoded = regenerated[0].float().cpu().numpy()
        soundfile.write(out, decoded, SAMPLE_RATE, subtype="PCM_16")
        replay, _ = soundfile.read(out, dtype="float32")
        comparable = measure_mel(torch.as_tensor(replay, device="cuda")[None], mel)
        if comparable.shape != target.shape:
            raise ValueError(f"render and source mel clocks disagree for {name}")
        measured[name] = {"source_sha256": item["audio_sha256"], "replay_sha256": digest(out),
                          "source_len_24khz": waveform.shape[-1], "replay_len_24khz": len(replay),
                          "source_rms_p90_dbfs": rms_p90_db(waveform[0].cpu().numpy()),
                          "replay_rms_p90_dbfs": rms_p90_db(replay),
                          "log_mel_mae": (comparable - target).abs().mean().item()}
        print(f"{len(measured)}/{len(records)} {name}", flush=True)
    checks = []
    for row in holdout:
        a, b = (measured[row[key]] for key in ("a", "b"))
        delta = {arm: b[f"{arm}_rms_p90_dbfs"] - a[f"{arm}_rms_p90_dbfs"] for arm in ("source", "replay")}
        sign = 1. if row["stronger"] == row["b"] else -1.
        checks.append({**row, "rms_delta_db": delta, "same_rms_order": (delta["source"] * delta["replay"] > 0),
                       "source_rms_matches_listener": delta["source"] * sign > 0,
                       "replay_rms_matches_listener": delta["replay"] * sign > 0})
    write_json(args.out / "summary.json", {
        "scope": "Measured nonverbal human mels through frozen original HiFT, distinct from regenerated Talker latents",
        "manifest_sha256": args.manifest_sha256, "audit_sha256": args.audit_sha256,
        "mel_source_sha256": args.mel_source_sha256, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "voices": len({row["speaker"] for row in records.values()}), "ranks": checks, "samples": measured,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "audit", "upstream", "model", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("manifest-sha256", "audit-sha256", "mel-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--seed", type=int, default=20261207)
    run(parser.parse_args())
