"""Fit delivery through the native residual with the Talker and hard codes frozen."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_reference_residual import differentiate_chunk
from fit_graded_native_delivery import load_training_data, periodicity, prepare, validate_case_splits
from fit_graded_order import onset_excess
from fit_laugh_text_trajectory import log_pitch
from fit_talker_code_targets import emit
from native_hift_replay import render_with_excitation


GRADES = ("light", "strong")
GAIN_LIMIT = .65


def gain_mels(example, base, residual, gain):
    """Differentiate the continuous E2 input while retaining the exact stock code stream."""
    conditioning = base + residual * (gain[:, None] - 1.)
    blocks = list(example.mels)
    for index, stream, baseline in example.streams:
        start = index * stream.ch
        stop = start + blocks[index].shape[-1]
        chunk = conditioning[None, :, start:stop]
        blocks[index] = blocks[index] + (differentiate_chunk(stream, chunk, recompute=True) - baseline)
    return torch.cat(blocks, dim=-1)


def measure_delivery(core, example, mel, audio):
    _, pitch = log_pitch(core.hift, mel)
    measured = torch.stack((example.word_mel @ pitch, periodicity(audio, example.samples, example.lags)), dim=-1)
    protected = ~example.centers
    reference = torch.cat(example.mels, dim=-1)
    protection = F.smooth_l1_loss(mel, reference, reduction="none")
    protection = (protection * protected).sum() / (protected.sum() * mel.shape[1]).clamp_min(1)
    if example.onsets is not None:
        protection = protection + onset_excess(audio, example.onsets)
    return measured - example.base[:, :2], protection


def fitting_inputs(args, parent):
    all_cases = []
    sources = []
    identity = None
    for root, prefix in ((args.original, ""), (args.supplement, "additional_")):
        plan, source, inputs, _ = load_training_data(root, parent[f"{prefix}registration_sha256"],
                                                     parent[f"{prefix}mels_sha256"])
        all_cases.extend(plan["rows"])
        if identity is None:
            identity = source
        elif any(source[field] != identity[field] for field in ("voice_sha256", "audit_sha256", "upstream_commit")):
            raise ValueError("Use one original voice and engine in both fitting cohorts")
        sources.extend(row for row in inputs if row[1]["split"] == "train")
    validate_case_splits(all_cases)
    return sources, identity


def fit(args):
    parent = read_pinned(args.registration, args.registration_sha256)
    sources, identity = fitting_inputs(args, parent)
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("The residual fit requires the native hard-code decoder route")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "registered_training_cases": len(sources)})
    prepared = []
    with torch.no_grad():
        for index, row in enumerate(sources, 1):
            example = prepare(row[0], engine, core, *row[1:], measure_onsets=True)
            if example is not None:
                _, base, residual = emit(core.m2, example.frames, len(example.code_reference))
                prepared.append((example, base, residual.T.contiguous()))
            print(f"prepared {index}/{len(sources)} eligible={len(prepared)}", flush=True)
    if not prepared:
        raise ValueError("The training corpus must contain independently timed voiced targets")
    width = prepared[0][1].shape[0]
    styles = parent["styles"]
    weights = torch.nn.Parameter(torch.zeros(len(styles), len(GRADES), width, device="cuda"))
    optimizer = torch.optim.AdamW((weights,), lr=.025, foreach=False)
    counts = Counter(example.style for example, _, _ in prepared)
    order = [(index, grade) for index in range(len(prepared)) for grade in range(len(GRADES))]
    diagnostics = []
    epochs = 2
    total = epochs * len(order)
    scale = torch.tensor([3., 6.], device=weights.device)
    for epoch in range(epochs):
        for index, grade in Random(identity["seed"] + epoch).sample(order, len(order)):
            sample, base, residual = prepared[index]
            gain = 1. + GAIN_LIMIT * weights[styles.index(sample.style), grade].tanh()
            mel = gain_mels(sample, base, residual, gain)
            audio = render_with_excitation(core.hift, mel, sample.hift_windows, recompute=True)
            shift, protection = measure_delivery(core, sample, mel, audio)
            desired = sample.targets[:, grade, :2]
            endpoint = F.smooth_l1_loss(shift / scale, desired / scale)
            signed = sample.targets[:, 1, :2] / scale
            wanted = ((desired / scale) * signed).sum() / signed.square().sum().clamp_min(1e-6)
            achieved = ((shift / scale) * signed).sum() / signed.square().sum().clamp_min(1e-6)
            progression = F.smooth_l1_loss(achieved, wanted, beta=.25)
            loss = endpoint + .35 * progression + .4 * protection + .05 * (gain - 1.).square().mean()
            if not loss.isfinite():
                raise ValueError(f"Nonfinite residual training loss for {sample.identifier}")
            optimizer.zero_grad(set_to_none=True)
            (loss / counts[sample.style] ** .5).backward()
            step = torch.nn.utils.clip_grad_norm_((weights,), 1., error_if_nonfinite=True)
            optimizer.step()
            diagnostics.append({"case": sample.identifier, "grade": GRADES[grade], "endpoint": endpoint.item(),
                                "target_projection": wanted.item(), "signed_projection": achieved.item(),
                                "protection": protection.item(), "gradient": step.item()})
            print(f"update {len(diagnostics)}/{total} {sample.identifier} {GRADES[grade]} loss={loss.item():.6f}", flush=True)
    if not any(row["gradient"] > 0 for row in diagnostics):
        raise ValueError("No acoustic supervision reached the residual gains")
    gains = 1. + GAIN_LIMIT * weights.detach().cpu().tanh()
    path = args.out / "residual-gains.safetensors"
    save_file({"gain": gains.contiguous()}, path)
    write_json(args.out / "summary.json", {
        "scope": "Fitting-only voice control through the continuous E2 residual with original Talker hard codes",
        "registration_sha256": args.registration_sha256, "original_registration_sha256": parent["registration_sha256"],
        "additional_registration_sha256": parent["additional_registration_sha256"],
        "voice_sha256": identity["voice_sha256"], "audit_sha256": identity["audit_sha256"],
        "checkpoint_sha256": digest(path), "styles": styles, "grades": list(GRADES), "training_cases": counts,
        "registered_training_cases": len(sources), "gain_limit": GAIN_LIMIT, "updates": diagnostics,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "supplement", "registration", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    fit(parser.parse_args())
