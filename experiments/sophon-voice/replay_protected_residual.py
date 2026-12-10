"""Compare archived native conditioning with the same predicted codes and no residual."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from fit_e2_reference_residual import code_conditioning, load_frozen_decoder, render_codes, write_waveform
from fit_protected_talker_frames import checked_features, read_inputs, read_jsonl
from fit_talker_code_targets import emit
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify


@torch.no_grad()
def run(args):
    corpus, samples, features, cases = read_inputs(args)
    ledger = args.archive / "waveforms.jsonl"
    verify(ledger, args.archive_ledger_sha256)
    rows = read_jsonl(ledger)
    plan = json.loads((args.archive / "run.json").read_bytes())
    case_ids = [pair["target"] for pair, _, _ in cases]
    if plan["seed"] != args.seed or plan["cases"] != case_ids or [row["id"] for row in rows] != case_ids:
        raise ValueError("archived refinement uses a different case order or stochastic seed")
    adapter, decoder, speaker, hift, _, stream_type, prompt_cache, _ = load_frozen_decoder(args)
    args.out.mkdir(mode=0o700)
    (args.out / "run.json").write_text(json.dumps({
        "scope": "read-only conditioning ablation on previously scored protected recordings",
        "archive_sha256": sha256(ledger), "cases": case_ids, "sample_rate_hz": SAMPLE_RATE,
        "arms": ["native_replay", "native_codes_only"],
        "seed": args.seed, "decoder_steps": 2, "mel_hop_samples": HOP,
    }, indent=2) + "\n")
    folder = args.panel / "features"
    with (args.out / "waveforms.jsonl").open("x", encoding="utf-8", buffering=1) as output:
        for index, ((pair, _, _), previous) in enumerate(zip(cases, rows, strict=True), start=1):
            key = pair["target"]
            target = samples[key]
            source = corpus / target["audio"]["path"]
            verify(source, previous["source_sha256"])
            frames = args.archive / f"{key}-refined.safetensors"
            verify(frames, previous["refined_sha256"])
            human = checked_features(folder, target, features[key])
            refs = [checked_features(folder, samples[ref], features[ref]) for ref in pair["references"]]
            prompt, prompt_mel, _ = code_conditioning(refs[0], adapter)
            vectors = torch.stack([F.normalize(ref["embedding"].float(), dim=-1) for ref in refs])
            identity = speaker(F.normalize(vectors.mean(dim=0), dim=-1))
            labels = human["speech_token"].flatten().long()
            logits, native, residual = emit(adapter, load_file(frames, device="cuda")["frames"].float(), len(labels))
            predicted = logits.argmax(-1)
            correct = int((predicted == labels).sum())
            if (correct, len(labels)) != (previous["code_exact"], previous["code_count"]):
                raise ValueError(f"archived native code accuracy changed for {key}")
            code_only, measured, _ = code_conditioning({**human, "speech_token": predicted.reshape_as(human["speech_token"])}, adapter)
            arms = {}
            for arm, conditioning in (("native_replay", native.unsqueeze(0)), ("native_codes_only", code_only)):
                prompt_cache.clear()
                stream = stream_type(decoder, prompt, prompt_mel, identity, ch=16, left=12, nt=2, cfg=0)
                mel = render_codes(stream, conditioning)
                torch.cuda.manual_seed(args.seed + index)
                waveform, _ = hift.inference(mel, finalize=True)
                arms[arm] = {**write_waveform(args.out / f"{key}-{arm}.wav", waveform, mel.shape[-1]),
                             "source_log_mel_mae": float((mel - measured).abs().mean())}
            old_arms = previous["arms"]
            row = {**previous, "arms": arms, "native_replay_exact": arms["native_replay"]["sha256"] == old_arms["refined_native"]["sha256"],
                   "code_only_equals_direct_control": arms["native_codes_only"]["sha256"] == old_arms["matched_code_control"]["sha256"],
                   "residual_rms": float(residual.square().mean().sqrt()),
                   "conditioning_residual_remainder_max": float((native - code_only[0] - residual.T).abs().max())}
            print(json.dumps(row, ensure_ascii=False), file=output)
            (args.out / "ready").touch()
            print(f"{index}/200 native exact={row['native_replay_exact']} control exact={row['code_only_equals_direct_control']}", flush=True)
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "panel", "upstream", "snapshot", "archive", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("upstream-revision", "archive-ledger-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
