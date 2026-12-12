"""Verify phrase acoustic gradients reach the original Talker conditioning input."""

from argparse import ArgumentParser
from copy import copy
import os
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import differentiate_chunk
from fit_native_delivery import native_retention, projected_frames
from fit_talker_strength_readout import decoder_mels, register_rows
from native_delivery_pitch import load_engine
from probe_phrase_delivery_gradient import PhraseDeliveryReadout, load_mel
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def adapter_chunks(engine, core, frames, take):
    render = engine.Render(core, take["language"])
    for plan in take["native_adapter_plans"]:
        start, stop, _, _ = plan
        project = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
        render.ad_apply(project, plan)
    count = sum(take["native_decoder_batches"])
    chunks = [render.take(True, len(frames)) for _ in range(count)]
    if any(chunk is None for chunk in chunks) or render.take(True, len(frames)) is not None:
        raise ValueError("The registered native adapter schedule changed")
    return [chunk[0] for chunk in chunks]


def check_case(engine, core, readout, row, mel):
    take = row["arms"]["stock"]
    path = take["waveform"].with_suffix(".safetensors")
    if digest(path) != take["latent_sha256"]:
        raise ValueError(f"Registered original Talker frames changed for {path}")
    source = load_file(path, device="cuda")
    frames = source["frames"]
    clock = take["text_alignment"]
    native = (frames, clock["pre_step_cursors"])
    example = (frames, source["text_memory"], None, clock)
    model = core.m
    with torch.no_grad():
        neutral = native_retention(model, engine.S, native, example, None)
        inference_reference = projected_frames(model, engine.S, neutral, training=False)
        stream = engine.Render(core, take["language"]).v2
        stream.use_graph = False
        history, original = [], []
        eager_chunks = adapter_chunks(engine, core, frames, take)
        for chunk in eager_chunks:
            frozen = copy(stream)
            frozen.chunks = list(stream.chunks)
            history.append(frozen)
            expected = differentiate_chunk(frozen, chunk, recompute=False)
            emitted = stream.gen(chunk)
            torch.testing.assert_close(expected, emitted, rtol=1e-5, atol=2e-6)
            original.append(emitted)
        eager = torch.cat(original, dim=-1)[0]
        archived = torch.as_tensor(mel, device=eager.device)
        if eager.shape != archived.shape:
            raise ValueError("Eager replay and archived native mel lost clock parity")

    def training_projection(condition):
        decoded = native_retention(model, engine.S, native, example, condition)
        return projected_frames(model, engine.S, decoded, training=True)

    # Frozen anchor and learned condition need the same execution path through BF16 attention.
    neutral_condition = torch.zeros_like(model.bos, dtype=torch.float32, requires_grad=True)
    reference = training_projection(neutral_condition).detach()
    condition = torch.zeros_like(neutral_condition, requires_grad=True)
    predicted = training_projection(condition)
    torch.testing.assert_close(predicted, reference, rtol=0, atol=0)
    recovered = frames.float() + (predicted - reference)
    neutral_frames = frames.detach().float().requires_grad_()
    training_chunks = [chunk.detach() for chunk in adapter_chunks(engine, core, neutral_frames, take)]
    conditioning = adapter_chunks(engine, core, recovered, take)
    saved_in_context, changed_in_context = [], []
    for past, anchor, current, native_chunk in zip(history, training_chunks, conditioning, eager_chunks, strict=True):
        torch.testing.assert_close(current, anchor, rtol=0, atol=0)
        # Preserve each original neutral chunk and backpropagate the learned change on the same training path.
        frozen = differentiate_chunk(past, native_chunk.detach().requires_grad_(), recompute=True).detach()
        changed = differentiate_chunk(past, native_chunk + (current - anchor), recompute=True)
        saved_in_context.append(frozen)
        changed_in_context.append(changed)
    frozen_mels = torch.cat(saved_in_context, dim=-1)[0]
    trained_mels = torch.cat(changed_in_context, dim=-1)[0]
    torch.testing.assert_close(trained_mels, frozen_mels, rtol=0, atol=0)
    revised = eager + (trained_mels - frozen_mels)
    torch.testing.assert_close(revised, eager, rtol=1e-5, atol=2e-6)
    values = readout(revised)
    norms = []
    for axis in range(len(values)):
        gradient, = torch.autograd.grad(values[axis], condition, retain_graph=axis + 1 < len(values))
        norm = gradient.norm()
        if not torch.isfinite(gradient).all() or norm <= 0:
            raise ValueError(f"Native condition lost the gradient for {row['id']} axis {axis}")
        norms.append(float(norm))
    return {"id": row["id"], "style": row["style"], "mel_frames": eager.shape[-1], "condition_gradients": norms,
            "original_inference_training_frame_mae": float((inference_reference - reference).abs().mean()),
            "original_inference_training_adapter_mae": float(torch.cat([torch.flatten((a - b).abs())
                                                                         for a, b in zip(eager_chunks, training_chunks, strict=True)]).mean()),
            "original_inference_training_e2_mae": float((eager - frozen_mels).abs().mean()),
            "eager_archive_mel_mae": float((eager - archived).abs().mean()), "response": values.detach().tolist()}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Original Talker gradient proof requires its exact broker scope")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    rows, settings, sources = register_rows(args, calibration, direction)
    mels = decoder_mels(args, rows, settings, sources)
    original = read_pinned(args.native_mels, args.native_mels_sha256)
    phrase = read_pinned(args.phrase, args.phrase_sha256)
    prior = read_pinned(args.proof, args.proof_sha256)
    audit = read_pinned(args.audit, original["audit_sha256"])
    if (audit["conditioning"]["sha256"] != args.voice_sha256 or prior["phrase_sha256"] != args.phrase_sha256
            or prior["mel_receipt_sha256"] != args.native_mels_sha256 or prior["waveforms"] != 24
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Original Talker and frozen readout provenance failed verification")
    verify_speech_assets(args.model, audit)
    voice_path = args.phrase.with_name("frame-voicing.npz")
    energy_path = args.proof.with_name("relative-energy.npz")
    if digest(voice_path) != phrase["selected_readout"]["sha256"] or digest(energy_path) != prior["relative_energy_sha256"]:
        raise ValueError("Frozen voicing or energy weights changed")
    with np.load(voice_path, allow_pickle=False) as voice, np.load(energy_path, allow_pickle=False) as energy:
        voicing = dict(voice)
        mel_energy = energy["coefficients"][-60:]
    torch.manual_seed(calibration["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model)
    readout = PhraseDeliveryReadout(core.hift.f0_predictor, voicing, mel_energy).to("cuda")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    styles = sorted({row["style"] for row in rows})
    result = []
    for index, style in enumerate(styles, 1):
        row = min((row for row in rows if row["style"] == style),
                  key=lambda row: (row["arms"]["stock"]["replay_samples"], row["id"]))
        mel = load_mel(mels[row["arms"]["stock"]["waveform"]])
        result.append(check_case(engine, core, readout, row, mel))
        print(f"{index}/{len(styles)} {row['id']} both original Talker condition gradients verified", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Teacher-forced Talker to frozen eager E2 and HiFT on one training script per style",
        "audit_sha256": original["audit_sha256"], "proof_sha256": args.proof_sha256,
        "mel_receipt_sha256": args.native_mels_sha256, "scripts": len(result), "rows": result,
        "gpu": args.gpu, "memory_mib": args.memory_mib, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "stock", "capture", "native-mels", "phrase", "proof", "audit",
                 "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calibration", "direction", "native-mels", "phrase", "proof", "voice"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
