"""Fit a shared, bounded residual gain through the original E2 decoder."""

import argparse
import importlib
import os
from pathlib import Path
from random import Random
import sys

from safetensors.torch import load_file
import torch
from torch import nn

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import differentiate_chunk
from fit_shared_talker import verify_capture_model
from fit_talker_code_targets import emit
from replay_native_lexical_conditioning import NativeCodecTrace
from replay_saved_talker_frames import prime_renderer, render
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = {"scalar-gain": 1, "band-gain": 80}


def load_cases(args):
    selected = read_pinned(args.source / "registration/selection.json", args.selection_sha256)
    fit = read_pinned(args.source / "fit/summary.json", args.fit_sha256)
    trace = read_pinned(args.conditioning / "audio/manifest.json", args.trace_sha256)
    if (fit["selection_sha256"] != args.selection_sha256 or trace["selection_sha256"] != args.selection_sha256
            or trace["fit_sha256"] != args.fit_sha256 or trace["voice_sha256"] != args.audit_data["conditioning"]["sha256"]):
        raise ValueError("the decoder fit must share the verified voice and native code traces")
    fitted = {row["id"]: row["arms"]["first-word-weighted"] for row in fit["rows"]}
    traced = {row["id"]: row for row in trace["rows"]}
    if not fitted.keys() == traced.keys() == {row["id"] for row in selected["cases"]}:
        raise ValueError("the code fit and runtime trace cover different utterances")
    return [(row, fitted[row["id"]], traced[row["id"]]) for row in selected["cases"]]


def load_inputs(args, case, fit, trace):
    frames = args.source / "fit" / fit["file"]
    human = args.codec / case["codec_file"]
    codes = args.conditioning / "audio" / trace["trace"]
    for path, fingerprint in ((frames, fit["sha256"]), (human, case["codec_file_sha256"]),
                              (codes, trace["trace_sha256"])):
        if digest(path) != fingerprint:
            raise ValueError(f"decoder inputs changed for {case['id']}")
    acoustic = load_file(human, device="cuda")
    runtime = load_file(codes, device="cuda")
    reference = acoustic["speech_token"].flatten().long()
    if not torch.equal(reference, runtime["reference_codes"]):
        raise ValueError("native traces and original codec targets have different source codes")
    gold = acoustic["speech_feat"].transpose(1, 2).float()
    return load_file(frames, device="cuda")["frames"], reference, runtime["fitted_native_codes"], gold


def read_controls(core, frames, original_codes, gold):
    with torch.no_grad():
        logits, full, residual = emit(core.m2, frames, len(original_codes))
        if not torch.equal(logits.argmax(-1), original_codes):
            raise ValueError("fitter and original single-window runtime disagree on the frozen codes")
        residual = residual.T.unsqueeze(0).float()
        code_only = full.unsqueeze(0).float() - residual
        if code_only.shape != residual.shape or gold.shape[-1] > full.shape[-1]:
            raise ValueError("the acoustic fit must use the registered native output clock")
    return code_only, residual


def supervised_chunk(stream, base, residual, gold, gain, *, voice_weight, check, train):
    conditioning = base + residual * gain
    if train:
        with torch.no_grad():
            voice_anchor = differentiate_chunk(stream, base, recompute=False)
        prediction = differentiate_chunk(stream, conditioning, recompute=True)
        count = gold.shape[-1]
        loss = ((prediction[:, :, :count] - gold).abs().mean()
                + voice_weight * (prediction - voice_anchor).abs().mean())
        loss.backward()
        value = float(loss.detach())
    with torch.no_grad():
        if check:
            mirror = differentiate_chunk(stream, conditioning.detach(), recompute=False)
        output = stream.gen(conditioning.detach())
        if check:
            torch.testing.assert_close(mirror, output, atol=1e-6, rtol=1e-5)
    return value if train else float((output[:, :, :gold.shape[-1]] - gold).abs().mean())


def score_clip(core, engine, row, gain, *, parameter=None, optimizer=None, voice_weight=0.):
    base, residual, gold = row
    stream = engine.Render(core, "en").v2
    stream.use_graph = False
    numerator = 0.
    for first in range(0, base.shape[-1], stream.ch):
        last = first + stream.ch
        desired = gold[:, :, first:last]
        training = optimizer is not None
        if training:
            optimizer.zero_grad(set_to_none=True)
            gain = parameter.sigmoid()
        if not desired.numel():
            break
        value = supervised_chunk(stream, base[:, :, first:last], residual[:, :, first:last], desired,
                                 gain.reshape(1, -1, 1), voice_weight=voice_weight,
                                 check=first == 0, train=training)
        if training:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError("no finite shared gradient through the original E2 flow")
            optimizer.step()
        numerator += value * desired.shape[-1]
    return numerator / gold.shape[-1]


def fit_gains(args, engine, core, cases):
    arms = {"code-only": torch.zeros(1, device="cuda"), "original-residual": torch.ones(1, device="cuda")}
    rows = {"train": [], "dev": []}
    for case, fit, trace in cases:
        if case["split"] not in rows:
            continue
        frames, _, original_codes, gold = load_inputs(args, case, fit, trace)
        code, residual = read_controls(core, frames, original_codes, gold)
        rows[case["split"]].append((case["id"], (code, residual, gold)))
    if not all(rows.values()):
        raise ValueError("the fit needs separate training and validation utterances")
    for name, width in ARMS.items():
        parameter = nn.Parameter(torch.full((width,), -1.38629436, device="cuda"))
        optimizer = torch.optim.Adam([parameter], lr=args.rate)
        training = []
        for epoch in range(args.epochs):
            order = list(rows["train"])
            Random(args.seed + epoch).shuffle(order)
            for key, values in order:
                loss = score_clip(core, engine, values, None, parameter=parameter, optimizer=optimizer,
                                  voice_weight=args.voice_weight)
                training.append({"id": key, "epoch": epoch + 1, "loss": loss})
                print(name, epoch + 1, key, round(loss, 5), flush=True)
        arms[name] = parameter.sigmoid().detach()
        write_json(args.out / f"{name}-fit.json", {"rows": training, "gain": arms[name].cpu().tolist()})
    validation = {name: {key: score_clip(core, engine, values, gain) for key, values in rows["dev"]}
                  for name, gain in arms.items()}
    write_json(args.out / "fit.json", {
        "scope": "Shared residual gain learned through the frozen two-step E2 decoder.",
        "fit_sha256": args.fit_sha256, "selection_sha256": args.selection_sha256,
        "trace_sha256": args.trace_sha256, "voice_sha256": args.audit_data["conditioning"]["sha256"],
        "epochs": args.epochs, "rate": args.rate, "voice_weight": args.voice_weight, "seed": args.seed,
        "gains": {name: arms[name].cpu().tolist() for name in ARMS}, "development_log_mel_mae": validation,
    })


def replay_gains(args, engine, core, cases):
    trained = read_pinned(args.gains, args.gains_sha256)
    if (trained["fit_sha256"] != args.fit_sha256 or trained["selection_sha256"] != args.selection_sha256
            or trained["trace_sha256"] != args.trace_sha256
            or trained["voice_sha256"] != args.audit_data["conditioning"]["sha256"]):
        raise ValueError("shared parameter replay requires the original conditioning and voice")
    gains = {name: torch.tensor(values, device="cuda") for name, values in trained["gains"].items()}
    trace = NativeCodecTrace(engine, core)
    rows = []
    for index, (case, fitted, prior) in enumerate(cases):
        key = case["id"]
        frames, labels, expected, _ = load_inputs(args, case, fitted, prior)
        renders = {}
        for name, gain in gains.items():
            trace.begin(labels, "fitted-full", residual_gain=gain)
            pcm, plans, batches = render(engine, core, {"id": key, "language": "en"}, frames, index,
                                         args.seed + index)
            _, emitted, _ = trace.finish()
            if not torch.equal(emitted, expected):
                raise ValueError("gain replay changed the emitted native codes")
            audio = args.out / f"{key}-{name}.wav"
            _wav(audio, pcm)
            if len(pcm) // 2 != prior["arms"]["fitted-full"]["samples"]:
                raise ValueError("shared gain replay changed the original decoder duration")
            renders[name] = {"file": audio.name, "sha256": digest(audio), "samples": len(pcm) // 2,
                             "adapter_plans": plans, "decoder_batches": batches}
        rows.append({"id": key, "split": case["split"], "role": case["role"], "reference": case["reference"],
                     "arms": renders})
        print(key, "rendered", flush=True)
    trace.hook.remove()
    write_json(args.out / "manifest.json", {"rows": rows, "fit_summary_sha256": args.fit_sha256,
                                           "gains_sha256": args.gains_sha256})


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the gain comparison requires its negotiated CUDA device")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024 ** 2 <= capacity:
        raise ValueError("invalid native renderer allocator cap")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024 ** 2 / capacity)
    args.audit_data = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, args.audit_data["source_revision"]) != args.audit_data["upstream_sources"]:
        raise ValueError("native stack does not match its verified source")
    verify_capture_model(args.model, args.audit_data, None)
    cases = load_cases(args)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      E2V2_CFG="0", E2V2_KVC="0" if args.phase == "fit" else "1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    torch.manual_seed(args.seed)
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    (args.out / "ready").touch()
    try:
        if args.phase == "fit":
            for module in (core.m2, core.dec, core.aff, core.hift):
                module.requires_grad_(False)
            fit_gains(args, engine, core, cases)
        else:
            replay_gains(args, engine, core, cases)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "render"))
    for name in ("source", "conditioning", "audit", "model", "upstream", "codec", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection", "fit", "trace", "audit"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gains", type=Path)
    parser.add_argument("--gains-sha256")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rate", type=float, default=.02)
    parser.add_argument("--voice-weight", type=float, default=.2)
    options = parser.parse_args()
    if options.phase == "render" and (options.gains is None or options.gains_sha256 is None):
        parser.error("render requires a sealed fit")
    if min(options.epochs, options.rate) <= 0 or not 0 <= options.voice_weight <= 1:
        parser.error("invalid shared residual fit settings")
    run(options)
