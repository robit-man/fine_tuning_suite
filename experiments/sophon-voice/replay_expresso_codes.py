"""Decode held-out human speech codes through the pinned Phosphor voice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from fit_e2_reference_residual import code_conditioning, load_frozen_decoder, render_codes, write_waveform
from fit_shared_talker import verify_assets
from hift_reference_oracle import SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.audit import _verified_sources


def run(args):
    for path, digest in ((args.audit, args.audit_sha256), (args.corpus, args.corpus_sha256),
                         (args.frontend / "contract.json", args.frontend_sha256)):
        verify(path, digest)
    audit = json.loads(args.audit.read_bytes())
    verify_assets(args.model, audit)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native decoder sources differ from the registered audit")
    manifest = json.loads(args.corpus.read_bytes())
    contract = json.loads((args.frontend / "contract.json").read_bytes())
    if (contract["admission"]["manifest_sha256"] != args.corpus_sha256
            or contract["upstream_revision"] != audit["source_revision"]):
        raise ValueError("frontend features need to match the pinned corpus and native revision")
    index = {row["id"]: row for row in manifest["samples"] if row["split"] == "dev"}
    records = [json.loads(line) for line in (args.frontend / "dev.jsonl").read_text().splitlines()]
    if len(records) != len(index) or {row["id"] for row in records} != index.keys():
        raise ValueError("development feature ledger has missing or unexpected records")
    usable = [row for row in records if "feature_sha256" in row]
    if not usable:
        raise ValueError("no development recordings survived native frontend extraction")
    decoder_args = SimpleNamespace(upstream=args.upstream, snapshot=args.model, gpu=args.gpu,
                                   upstream_revision=audit["source_revision"], memory_mib=args.memory_mib,
                                   seed=args.seed)
    adapter, decoder, speaker, hift, _, stream_type, prompt_cache, _ = load_frozen_decoder(decoder_args)
    voice = load_file(args.model / "voices/chelsie.safetensors", device="cuda")
    prompt = voice["prompt_mu.en"]
    prompt_mel = voice["prompt_mel.en"]
    identity = speaker(voice["spk.en"].float())
    args.out.mkdir(mode=0o700)
    plan = {"scope": "Native code-to-wave reconstruction with pinned default clone and frozen E2 and HiFT",
            "cases": [row["id"] for row in usable],
            "rejected": [row["id"] for row in records if "feature_sha256" not in row],
            "sample_rate_hz": SAMPLE_RATE, "arms": ["default_voice_native_codes"],
            "audio_source_sha256": args.corpus_sha256, "frontend_sha256": args.frontend_sha256,
            "audit_sha256": args.audit_sha256, "voice_sha256": audit["conditioning"]["sha256"],
            "dev_feature_ledger_sha256": sha256(args.frontend / "dev.jsonl"), "seed": args.seed}
    (args.out / "run.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (args.out / "waveforms.jsonl").open("x", buffering=1) as ledger, torch.inference_mode():
        for number, row in enumerate(usable, 1):
            key = row["id"]
            source = index[key]
            feature_path = (args.frontend / row["feature_file"]).resolve(strict=True)
            if (Path(key).name != key or not feature_path.is_relative_to(args.frontend.resolve())
                    or row["wav_sha256"] != source["audio"]["sha256"]):
                raise ValueError("native feature ledger has mismatched source provenance")
            source_audio = args.corpus.parent / source["audio"]["path"]
            verify(source_audio, row["wav_sha256"])
            verify(feature_path, row["feature_sha256"])
            features = load_file(feature_path, device="cuda")
            conditioning, measured, _ = code_conditioning(features, adapter)
            torch.cuda.manual_seed(args.seed + number)
            prompt_cache.clear()
            stream = stream_type(decoder, prompt, prompt_mel, identity, ch=16, left=12, nt=2, cfg=0)
            mel = render_codes(stream, conditioning)
            torch.cuda.manual_seed(args.seed + number)
            waveform, _ = hift.inference(mel, finalize=True)
            proof = write_waveform(args.out / f"{key}-default_voice_native_codes.wav", waveform, mel.shape[-1])
            proof["source_log_mel_mae"] = float((mel - measured).abs().mean())
            print(json.dumps({"id": key, "speaker": source["speaker_id"], "style": source["style"],
                              "reference": source["text_verbatim"], "source": str(source_audio.resolve()),
                              "source_sha256": row["wav_sha256"], "source_samples": source["audio"]["frames"],
                              "arms": {"default_voice_native_codes": proof}}, ensure_ascii=False), file=ledger)
            if number == 1:
                (args.out / "ready").touch()
            print(f"{number}/{len(usable)} {key}", flush=True)
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "corpus", "frontend", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "corpus-sha256", "frontend-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
