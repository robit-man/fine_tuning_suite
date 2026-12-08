"""Re-render verified native E2 mels with a bounded pre-word HiFT voicing test."""

import argparse
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from fit_breath_voicing import f0_features, unvoiced_scores
from fit_shared_talker import verify_assets
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


ARMS = ("stock", "fitted-gate", "unvoiced-oracle")


@contextmanager
def capture_mels(engine, collected):
    original = engine.Render

    class TracedRender(original):
        def after_mel(self, mel, final):
            collected.append(mel.clone())
            return super().after_mel(mel, final)

    engine.Render = TracedRender
    try:
        yield
    finally:
        engine.Render = original


def render_mel(hift, mel, arm, fitted, threshold, prefix, native_gate, seed):
    predictor = hift.f0_predictor
    original = predictor.forward
    metrics = {}

    def forward(speech_feat, finalize=True):
        if not finalize:
            raise ValueError("this diagnostic compares complete mel arrays")
        f0 = original(speech_feat, finalize=finalize)
        eligible = (torch.arange(f0.shape[-1], device=f0.device) < prefix) & (f0 > native_gate)
        if arm == "fitted-gate":
            features, _ = f0_features(predictor, speech_feat)
            removed = eligible & (unvoiced_scores(features, fitted) >= threshold)
        elif arm == "unvoiced-oracle":
            removed = eligible
        else:
            removed = torch.zeros_like(eligible)
        metrics.update(native_harmonic_prefix_frames=int(eligible.sum()), suppressed_harmonic_frames=int(removed.sum()))
        return f0.masked_fill(removed, 0)

    predictor.forward = forward
    try:
        torch.manual_seed(seed)
        waveform, _ = hift.inference(mel, finalize=True)
    finally:
        predictor.forward = original
    if waveform.shape != (1, mel.shape[-1] * HOP) or not torch.isfinite(waveform).all():
        raise ValueError("offline vocoder changed waveform geometry or produced nonfinite samples")
    return waveform, metrics


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("native replay requires the broker-scoped CUDA device")
    memory = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory <= 1:
        raise ValueError("native replay memory cap must fit the leased CUDA device")
    torch.cuda.set_per_process_memory_fraction(memory)
    torch.set_num_threads(2)
    for path, checksum in ((args.audit, args.audit_sha256), (args.panel, args.panel_sha256),
                           (args.fit / "summary.json", args.fit_sha256),
                           (args.capture / "summary.json", args.capture_sha256)):
        verify(path, checksum)
    audit = json.loads(args.audit.read_text())
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the stock native runtime differs from its frozen audit")
    verify_assets(args.model, audit)
    fit = json.loads((args.fit / "summary.json").read_text())
    checkpoint = args.fit / "breath-voicing.safetensors"
    verify(checkpoint, fit["head_sha256"])
    if fit["audit_sha256"] != args.audit_sha256:
        raise ValueError("the acoustic gate was fitted on a different HiFT")
    fitted = load_file(checkpoint, device="cuda")
    capture = json.loads((args.capture / "summary.json").read_text())
    capture_rows = {row["id"]: (index, row) for index, row in enumerate(capture["rows"])}
    panel = json.loads(args.panel.read_text())
    if len(panel) != len({row["id"] for row in panel}) or not panel:
        raise ValueError("native replay panel must contain unique frozen observations")

    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(args.seed)
    core = engine.Core()
    if core.hift.m_source.l_sin_gen.voiced_threshold != fit["native_voiced_f0_threshold"]:
        raise ValueError("HiFT's native harmonic threshold changed")
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    try:
        for item in panel:
            identifier = item["id"]
            index, row = capture_rows[identifier]
            first_word = item["first_lexical_s"]
            if first_word is not None and row["text_alignment"]["token_ids"][0] != engine.S.P_ID:
                raise ValueError("a pre-word intervention needs a compiled leading event")
            frame_file = args.capture / f"{identifier}.safetensors"
            verify(frame_file, row["latent_sha256"])
            frames = load_file(frame_file, device="cuda")["frames"]
            mels = []
            torch.manual_seed(args.seed + index)
            with capture_mels(engine, mels):
                native = replay_latents(core, engine, row["language"], frames,
                                        row["native_adapter_plans"], row["native_decoder_batches"])
            original = args.capture / f"{identifier}.wav"
            verify(original, row["waveform_sha256"])
            mel = torch.cat(mels, dim=-1)
            prefix = int(max(0, (first_word or 0) - .12) * SAMPLE_RATE / HOP)
            if prefix >= mel.shape[-1]:
                raise ValueError("the pre-word window extends beyond the native mel clock")
            results = {}
            for arm in ARMS:
                waveform, metrics = render_mel(core.hift, mel, arm, fitted, fit["unvoiced_confidence_threshold"], prefix,
                                               fit["native_voiced_f0_threshold"], args.seed + index)
                gain = engine.Render.after_wav(SimpleNamespace(off=0), waveform, 0)
                pcm = (np.clip(gain, -1, 1) * 32767).astype("<i2").tobytes()
                dest = args.out / f"{identifier}-{arm}.wav"
                _wav(dest, pcm)
                results[arm] = {**metrics, "wav_sha256": sha256(dest), "samples": len(pcm) // 2}
            if prefix == 0 and len({value["wav_sha256"] for value in results.values()}) != 1:
                raise ValueError("an untouched native control produced different samples across arms")
            record = {"id": identifier, "first_lexical_s": first_word, "eligible_prefix_mel_frames": prefix,
                      "original_native_samples": len(native) // 2,
                      "native_waveform_sha256": row["waveform_sha256"], "arms": results}
            if args.save_e2_mels:
                mel_file = args.out / f"{identifier}-e2-mel.safetensors"
                save_file({"mel": mel.detach().cpu().contiguous()}, mel_file)
                record["e2_mel"] = {"file": mel_file.name, "sha256": sha256(mel_file),
                                    "frames_per_decoder_chunk": [chunk.shape[-1] for chunk in mels]}
            rows.append(record)
            print(identifier, json.dumps(results), flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    result = {"scope": "Full-utterance HiFT playback on frozen native E2 mels, with an offline pre-word intervention",
              "fit_sha256": args.fit_sha256, "panel_sha256": args.panel_sha256, "seed": args.seed,
              "capture_summary_sha256": args.capture_sha256, "voice_sha256": audit["conditioning"]["sha256"],
              "mel_hop_samples": HOP, "rows": rows}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "fit", "panel", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "fit-sha256", "panel-sha256", "capture-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--save-e2-mels", action="store_true", help="Preserve the exact native E2 mel frames for acoustic fitting")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
