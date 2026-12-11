"""Fit a residual on marked Talker text-memory positions through frozen native acoustics."""

from argparse import ArgumentParser
from copy import copy
from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
from random import Random
import sys

from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_reference_residual import differentiate_chunk
from fit_native_delivery import decode
from fit_talker_code_targets import emit, native_windows
from training_suite.training.sophon_voice.analysis_encoder import _atomic
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.talker import refine_from_zero


@dataclass
class WordExample:
    frames: torch.Tensor
    memory: torch.Tensor
    clock: dict
    marked: torch.Tensor
    anchor: torch.Tensor
    code_log_probs: torch.Tensor
    decoder_conditioning: torch.Tensor
    stock_mels: list
    local_streams: dict
    focus: torch.Tensor
    neighbors: torch.Tensor
    voiced: torch.Tensor
    stock_contrast: torch.Tensor
    wanted: torch.Tensor
    normalized: torch.Tensor
    pitch_available: bool


def setup(args, audit):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("word-control training requires exactly its broker GPU")
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the original Talker sources do not match the registered audit")
    verify_speech_assets(args.model, audit)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    limit = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(limit)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", E2V2_CFG="0", E2V2_KVC="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = engine.Core()
    with core.cv:
        core.stop = True
        core.cv.notify_all()
    core.th.join()
    for model in (core.m, core.m2, core.dec, core.aff, core.hift):
        model.eval().requires_grad_(False)
    core.hift.f0_predictor.to(torch.float64)
    return engine, core


def latent_prediction(engine, core, frames, memory, clock, *, training):
    decoded, _ = decode(core.m, engine.S, frames, memory, clock, clock["pre_step_cursors"], None)
    hidden, base = decoded.hidden[0, :-1], decoded.base_frames[0, :-1]

    def refine(hidden, base):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return refine_from_zero(core.m.fm, hidden, base, steps=engine.S.FNSTEP)

    return checkpoint(refine, hidden, base, use_reentrant=False) if training else refine(hidden, base)


def word_masks(row, count):
    centers = (torch.arange(count, device="cuda") + .5) * .02
    focus = torch.zeros_like(centers, dtype=torch.bool)
    neighbors = torch.zeros_like(focus)
    for offset, (start, end) in enumerate(row["word_clocks"]["directed"]):
        mask = focus if offset in row["target_indices"] else neighbors
        mask |= (start <= centers) & (centers < end)
    if not focus.any() or not neighbors.any() or (focus & neighbors).any():
        raise ValueError("emphasis and neighboring supervision require distinct native mel rows")
    return focus, neighbors


def acoustic_contrast(mels, f0, focus, neighbors, voiced):
    def energy(mask):
        band = mels[0, :, mask].flatten()
        return (torch.logsumexp(band, dim=0) - math.log(band.numel())) * (20 / math.log(10))

    level = energy(focus) - energy(neighbors)
    if voiced is None:
        return level[None]
    log_f0 = f0.clamp_min(40).log2()
    pitch = 12 * (log_f0[focus & voiced].mean() - log_f0[neighbors & voiced].mean())
    return torch.stack((level, pitch))


def pitch_prediction(core, mels):
    return core.hift.f0_predictor(mels.to(torch.float64), finalize=True)[0].float()


@torch.no_grad()
def prepare_row(args, engine, core, row):
    path = args.receipt / f"{row['directed']}.safetensors"
    if digest(path) != row["latent_sha256"]:
        raise ValueError("the native span input changed")
    tensors = load_file(path, device="cuda")
    frames, memory, clock = tensors["frames"], tensors["text_memory"], row["text_alignment"]
    count = row["pcm_samples"] // 960
    if row["pcm_samples"] % 960 or clock["text_context_length"] or len(memory) != len(clock["token_ids"]):
        raise ValueError("the native span has an unsupported emission clock")
    if tuple(map(tuple, row["adapter_plans"])) != tuple(native_windows(len(frames), core.m2.ad.la)):
        raise ValueError("the registered acoustic span does not match the released causal adapter")
    logits, mu, _ = emit(core.m2, frames, count)
    if mu.shape[-1] != count * 2:
        raise ValueError("the archived audio falls outside its native mel rows")
    focus, neighbors = word_masks(row, mu.shape[-1])
    stream = engine.Render(core, "en").v2
    stream.use_graph = False
    allowed = focus | neighbors
    stock_mels, local_streams = [], {}
    for block, chunk in enumerate(mu[None].split(stream.ch, dim=-1)):
        start = block * stream.ch
        if allowed[start:start + len(chunk[0, 0])].any():
            saved = copy(stream)
            saved.chunks = list(stream.chunks)
            expected = differentiate_chunk(saved, chunk, recompute=False)
            actual = stream.gen(chunk)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            local_streams[block] = saved
        else:
            actual = stream.gen(chunk)
        stock_mels.append(actual)
    mels = torch.cat(stock_mels, dim=-1)
    pitch = pitch_prediction(core, mels)
    voiced = pitch > 55
    human, stock = row["human_target"], row["stock_target"]
    key = "relative_pitch_semitones"
    pitch_available = (human[key] is not None and stock[key] is not None
                       and int((focus & voiced).sum()) >= 2 and int((neighbors & voiced).sum()) >= 2)
    measured = acoustic_contrast(mels, pitch, focus, neighbors, voiced if pitch_available else None)
    desired = [human["relative_power_db"] - stock["relative_power_db"]]
    if pitch_available:
        desired.append(human[key] - stock[key])
    marked = torch.zeros(len(memory), 1, dtype=torch.bool, device="cuda")
    marked[row["marked_tokens"]] = True
    anchor = latent_prediction(engine, core, frames, memory, clock, training=False)
    return WordExample(frames, memory, clock, marked, anchor, logits.log_softmax(-1), mu, stock_mels, local_streams,
                       focus, neighbors, voiced, measured, measured + torch.tensor(desired, device="cuda"),
                       torch.full_like(measured, 3.0), pitch_available)


def adjust_decoder_conditioning(conditioning, focus, residual):
    shift, *scale = residual.reshape(-1, conditioning.shape[0]).unbind()
    change = shift[:, None]
    if scale:
        change = change + conditioning * torch.tanh(scale[0])[:, None]
    return conditioning + change * focus


def acoustic_objective(engine, core, example, residual, *, training, decoder_conditioning=False):
    if decoder_conditioning:
        # Keep the native code and timing generation fixed. This feasibility fit uses
        # recognized word spans from the training fold to locate the acoustic supervision.
        mu = adjust_decoder_conditioning(example.decoder_conditioning, example.focus, residual)
        preservation = residual.new_zeros(())
    else:
        memory = (example.memory.float() + example.marked * residual).to(example.memory.dtype)
        prediction = latent_prediction(engine, core, example.frames, memory, example.clock, training=training)
        frames = example.frames + (prediction - example.anchor)
        logits, mu, _ = emit(core.m2, frames, len(example.code_log_probs))
        preservation = F.kl_div(logits.log_softmax(-1), example.code_log_probs, log_target=True, reduction="batchmean")
    stock = example.stock_mels
    result = list(stock)
    block_width = next(iter(example.local_streams.values())).ch
    for index, stream in example.local_streams.items():
        subset = mu[None, :, index * block_width:index * block_width + stock[index].shape[-1]]
        result[index] = differentiate_chunk(stream, subset, recompute=training)
    mels = torch.cat(result, dim=-1)
    pitch = pitch_prediction(core, mels) if example.pitch_available else None
    measured = acoustic_contrast(mels, pitch, example.focus, example.neighbors,
                                 example.voiced if example.pitch_available else None)
    surrounding = F.smooth_l1_loss(mels[..., ~example.focus], torch.cat(stock, dim=-1)[..., ~example.focus])
    return measured, .7 * preservation + .5 * surrounding


def objective(engine, core, example, residual, *, training):
    measured, stability = acoustic_objective(engine, core, example, residual, training=training)
    relative = F.smooth_l1_loss(measured / example.normalized, example.wanted / example.normalized)
    return relative + stability + .02 * residual.square().mean()


def graded_loss(stock, expected, measured_low, measured_high, low_controls, high_controls, scale):
    """Supervise both acoustic endpoints and the difference between them."""
    low_target = stock + (expected - stock) * low_controls[:stock.numel()]
    high_target = stock + (expected - stock) * high_controls[:stock.numel()]
    low = F.smooth_l1_loss(measured_low / scale, low_target / scale)
    high = F.smooth_l1_loss(measured_high / scale, high_target / scale)
    change = F.smooth_l1_loss((measured_high - measured_low) / scale, (high_target - low_target) / scale)
    return .5 * (low + high + change)


def factored_objective(engine, core, example, axes, mode, interval, *, training, decoder_conditioning=False):
    enabled = torch.as_tensor(mode if example.pitch_available else (1., 0.), device=axes.device)
    low_controls, high_controls = (enabled * level for level in interval)
    low, low_stability = acoustic_objective(engine, core, example, low_controls @ axes, training=training,
                                            decoder_conditioning=decoder_conditioning)
    high, high_stability = acoustic_objective(engine, core, example, high_controls @ axes, training=training,
                                              decoder_conditioning=decoder_conditioning)
    graded = graded_loss(example.stock_contrast, example.wanted, low, high, low_controls, high_controls,
                         example.normalized)
    return graded + .5 * (low_stability + high_stability) + .02 * axes.square().mean()


def fit(args):
    if args.decoder_conditioning and not args.factored:
        raise ValueError("decoder conditioning requires independently graded controls")
    if args.decoder_affine and not args.decoder_conditioning:
        raise ValueError("affine adjustment requires decoder conditioning")
    audit = read_pinned(args.audit, args.audit_sha256)
    plan = read_pinned(args.clocks, args.clocks_sha256)
    engine, core = setup(args, audit)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rng = Random(args.seed)
    rows = plan["rows"]
    scripts = sorted({row["script_sha256"] for row in rows})
    holdout = set(rng.sample(scripts, max(1, len(scripts) // 5)))
    train, check = [], []
    for index, row in enumerate(rows, 1):
        partition = check if row["script_sha256"] in holdout else train
        partition.append(prepare_row(args, engine, core, row))
        print(f"prepared {index}/{len(rows)} {row['directed']}", flush=True)
    width = train[0].decoder_conditioning.shape[0] if args.decoder_conditioning else core.m.bos.numel()
    if args.decoder_affine:
        width *= 2
    shape = (2, width) if args.factored else (width,)
    layer = "decoder_conditioning" if args.decoder_conditioning else "text_memory"
    weight_key = "marked_decoder_conditioning" if args.decoder_conditioning else "marked_text_residual"
    vector = torch.nn.Parameter(torch.zeros(shape, device="cuda"))
    optimizer = torch.optim.AdamW([vector], lr=.006, foreach=False)
    modes = ((1., 0.), (0., 1.), (1., 1.))

    @torch.no_grad()
    def evaluate():
        if args.factored:
            return sum(factored_objective(engine, core, row, vector, modes[index % len(modes)], (.4, 1.2),
                                          training=False, decoder_conditioning=args.decoder_conditioning).item()
                       for index, row in enumerate(check)) / len(check)
        return sum(objective(engine, core, row, vector, training=False).item() for row in check) / len(check)

    base = evaluate()
    print({"baseline": base, "train_pairs": len(train), "check_pairs": len(check)}, flush=True)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        for index, row in enumerate(rng.sample(train, len(train)), 1):
            optimizer.zero_grad(set_to_none=True)
            if args.factored:
                mode = modes[(index + epoch) % len(modes)]
                interval = (rng.uniform(.1, .6), rng.uniform(.9, 1.5))
                loss = factored_objective(engine, core, row, vector, mode, interval, training=True,
                                          decoder_conditioning=args.decoder_conditioning)
            else:
                loss = objective(engine, core, row, vector, training=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([vector], 1, error_if_nonfinite=True)
            optimizer.step()
            print(f"update {(epoch - 1) * len(train) + index}/{args.epochs * len(train)} {loss.item():.6f}", flush=True)
        score = evaluate()
        history.append(score)
        print({"epoch": epoch, "optimizer_check_loss": score}, flush=True)
        if score < (best["loss"] if best else base):
            checkpoint_path = args.out / "word-control.safetensors"
            _atomic(checkpoint_path, lambda file: file.write(save({weight_key: vector.detach().cpu()})))
            best = {"epoch": epoch, "loss": score, "checkpoint_sha256": digest(checkpoint_path)}
    write_json(args.out / "summary.json", {"scope": "Teacher-forced local prominence training with frozen Talker, E2 and HiFT",
                                           "control_layer": layer, "span_source": "recognized_native_training_words",
                                           "decoder_affine": args.decoder_affine,
                                           "audit_sha256": args.audit_sha256, "clocks_sha256": args.clocks_sha256,
                                           "control_axes": ["relative_energy", "pitch"] if args.factored else ["strength"],
                                           "training_strength_ranges": [[.1, .6], [.9, 1.5]] if args.factored else [[1., 1.]],
                                           "source_sha256": digest(Path(__file__)), "train_pairs": len(train),
                                           "check_pairs": len(check), "pitch_targets": sum(row.pitch_available for row in train),
                                           "optimizer_check_scripts": sorted(holdout), "baseline": base,
                                           "epochs": history, "best": best})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("receipt", "audit", "upstream", "model", "clocks", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "clocks-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--seed", type=int, default=20261206)
    cli.add_argument("--epochs", type=int, choices=range(1, 5), default=2)
    cli.add_argument("--factored", action="store_true")
    cli.add_argument("--decoder-conditioning", action="store_true")
    cli.add_argument("--decoder-affine", action="store_true")
    fit(cli.parse_args())
