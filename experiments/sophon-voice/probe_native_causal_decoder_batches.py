"""Isolate decoder and vocoder state advancement on identical native frame streams."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import wave

import numpy as np
import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


ARMS = ("stock", "e2-serial", "hift-serial", "causal-both")


def load(path):
    return read_pinned(path, digest(path))


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (24000, 2, 1):
            raise ValueError("Unexpected original PCM representation")
        return stream.readframes(stream.getnframes())


def render(engine, core, frames, row, arm):
    if arm == "stock":
        return replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"], row["native_decoder_batches"])
    # Match the source adapter receptive field exactly. Only the order of advancing
    # the two stateful acoustic stages changes within each originally batched tick.
    stream = engine.Render(core, row["language"])
    chunks, emitted = [], []
    for plan in row["native_adapter_plans"]:
        start, stop, _, _ = plan
        mu = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
        stream.ad_apply(mu, plan)
    for size in row["native_decoder_batches"]:
        blocks = [stream.take(True, len(frames)) for _ in range(size)]
        if any(block is None for block in blocks):
            raise ValueError("Native schedule does not cover the original feature stream")
        requests = [(stream.v2, features) for features, _ in blocks]
        if arm in ("e2-serial", "causal-both"):
            mels = [engine.e2b_all(core.eb, [request])[0] for request in requests]
        else:
            mels = engine.e2b_all(core.eb, requests)
        if arm in ("hift-serial", "causal-both"):
            for mel, (_, final) in zip(mels, blocks, strict=True):
                offset, done = stream.after_mel(mel, final)
                wav = engine.EN._hift_batch(core.hift, [(stream, offset, done)])[0]
                emitted.append(stream.after_wav(wav, offset))
        else:
            windows = [(stream, *stream.after_mel(mel, final)) for mel, (_, final) in zip(mels, blocks, strict=True)]
            wavs = engine.EN._hift_batch(core.hift, windows)
            emitted.extend(stream.after_wav(wav, offset) for wav, (_, offset, _) in zip(wavs, windows, strict=True))
    if stream.take(True, len(frames)) is not None:
        raise ValueError("Native schedule left unconsumed features")
    for block in emitted:
        chunks.append((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
    return b"".join(chunks)


def run(args):
    source = load(args.repeat / "registration.json")
    lineage = load(args.repeat / "repeat-lineage.json")
    if lineage["registration_sha256"] != digest(args.repeat / "registration.json"):
        raise ValueError("Repeat lineage and frozen seed plan differ")
    identity = load(Path(source["archives"]["0"]["root"]) / "capture/source.json")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700, exist_ok=True)
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu, "memory_mib": args.memory_mib})
    # Keep one original source per script and every observed alternate scheduling
    # that actually changed bytes. All original families, including failures, remain.
    schedules, originals = [], set()
    comparison = {row["id"]: row for row in lineage["rows"]}
    for case in source["rows"]:
        key = (case["archive"], case["source_id"])
        if key not in originals:
            originals.add(key)
            schedules.append((case, Path(source["archives"][key[0]]["root"]) / "capture", key[1], "original"))
        if not comparison[case["id"]]["pcm_exact"]:
            schedules.append((case, args.repeat / "capture", case["id"], "alternate"))
    rows = []
    for case, origin, name, variant in schedules:
        row = load(origin / f"{name}.json")
        wave_path, latent_path = origin / f"{name}.wav", origin / f"{name}.safetensors"
        if (not row["native_replay_exact"] or digest(wave_path) != row["waveform_sha256"]
                or digest(latent_path) != row["latent_sha256"]):
            raise ValueError(f"Archive capture changed: {name}")
        frames = load_file(latent_path, device="cuda")["frames"]
        original = read_pcm(wave_path)
        takes = {}
        identifier = f'{case["archive"]}-{name}'
        for arm in ARMS:
            pcm = render(engine, core, frames, row, arm)
            if len(pcm) != len(original):
                raise ValueError(f"PCM duration changed for {identifier} {arm}")
            if arm == "stock" and pcm != original:
                raise ValueError(f"Stock replay changed for {identifier}")
            path = args.out / f"{identifier}-{arm}.wav"
            _wav(path, pcm)
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
            stock = np.frombuffer(original, dtype="<i2").astype(np.float64)
            takes[arm] = {"file": path.name, "sha256": digest(path), "samples": len(samples),
                          "stock_identical": pcm == original,
                          "stock_rms_delta": float(np.sqrt(np.mean((samples - stock) ** 2)) / 32768)}
            print(f"render {identifier} {arm}", flush=True)
        rows.append({"id": identifier, "source_id": case["source_id"], "archive": case["archive"],
                     "family": case["family"], "partition": case["partition"], "variant": variant,
                     "text": case["text"], "source_path": str(wave_path), "source_sha256": row["waveform_sha256"],
                     "decoder_batches": row["native_decoder_batches"], "takes": takes})
    groups = defaultdict(list)
    for row in rows:
        groups[row["archive"], row["source_id"]].append(row)
    comparisons = []
    for group in groups.values():
        if len(group) < 2:
            continue
        baseline = next(row for row in group if row["variant"] == "original")
        for alternate in group:
            if alternate is baseline:
                continue
            comparisons.append({"original": baseline["id"], "alternate": alternate["id"], "partition": alternate["partition"],
                                "identical": {arm: baseline["takes"][arm]["sha256"] == alternate["takes"][arm]["sha256"] for arm in ARMS}})
    write_json(args.out / "summary.json", {"scope": "Original-level fixed-frame native acoustic-state factorial; original batch sizes preserved, chronological E2/HiFT processing varied independently.",
               "lineage_sha256": digest(args.repeat / "repeat-lineage.json"), "rows": rows, "schedule_pairs": comparisons,
               "summary": {"schedules": len(rows), "replays": len(rows) * len(ARMS), "different_stock_pairs": len(comparisons),
                           "identical_pairs": {arm: sum(pair["identical"][arm] for pair in comparisons) for arm in ARMS}}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("repeat", "audit", "model", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    with torch.inference_mode():
        run(parser.parse_args())
