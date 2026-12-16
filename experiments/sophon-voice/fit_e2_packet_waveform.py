"""Fit a causal E2 correction through the original HiFT waveform decoder."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
import wave

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.signal import butter, sosfreqz
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import verified_word_clocks, word_catalog
from fit_e2_packet_residual import apply_residual, load_residual, protecting_frames
from fit_paired_whisper_mel import verified_file
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, bounds, cue_bounds


BANDS = ((25, 110), (400, 4000))
FILTER_PADDING = 2880
LEVEL_WIDTH = 432


@lru_cache(maxsize=128)
def band_response(length):
    padded = length + 2 * FILTER_PADDING
    frequencies = np.fft.rfftfreq(padded, 1 / SAMPLE_RATE)
    response = [np.abs(sosfreqz(butter(3, band, btype="bandpass", fs=SAMPLE_RATE, output="sos"),
                              worN=frequencies, fs=SAMPLE_RATE)[1])**2 for band in BANDS]
    return torch.from_numpy(np.stack(response)).float()


def band_levels(audio, response):
    padding = min(FILTER_PADDING, len(audio) - 1)
    if padding != FILTER_PADDING or len(audio) % HOP:
        raise ValueError("Waveform example must share a complete E2 audio clock")
    padded = torch.nn.functional.pad(audio[None, None], (padding, padding), mode="reflect")[0, 0]
    spectrum = torch.fft.rfft(padded)
    filtered = torch.fft.irfft(response * spectrum, n=len(padded))[..., padding:-padding]
    windows = filtered.reshape(len(BANDS), -1, HOP)[..., (HOP - LEVEL_WIDTH)//2:(HOP + LEVEL_WIDTH)//2]
    level = 10 * torch.log10(windows.square().mean(-1).clamp_min(1e-10))
    return level


def packet_projector(start, end):
    if end - start < 32:
        return None
    positions = torch.arange(start, end, dtype=torch.float64)
    phase = (positions + .5) * (torch.pi / 8)
    design = torch.stack((torch.ones_like(phase), torch.linspace(-1., 1., len(phase), dtype=phase.dtype),
                          phase.cos(), phase.sin()), dim=-1)
    return torch.linalg.pinv(design)[-2:].float()


@dataclass
class Example:
    evidence: dict
    mel: torch.Tensor
    stock: torch.Tensor
    windows: list
    response: torch.Tensor
    lex_weights: torch.Tensor
    cue_range: tuple
    projector: torch.Tensor | None
    stock_levels: torch.Tensor
    reference_pulse: float | None


@torch.no_grad()
def make_example(engine, hift, row, item, anchors, root, policy):
    path = verified_file(root / "context", row["file"], row["sha256"])
    mel = load_file(path, device=engine.dev)["stock"][None]
    waveform = root / "render" / f'{row["id"]}.wav'
    if digest(waveform) != row["waveform_sha256"]:
        raise ValueError("The original Talker PCM changed")
    with wave.open(str(waveform), "rb") as stream:
        expected = stream.readframes(stream.getnframes())
    windows, native = preserve_phase_windows(engine, hift, mel, row["schedule"], expected)
    if pcm16_bytes(render_with_excitation(hift, mel, windows)) != expected:
        raise ValueError("Training waveform path must reproduce the continuous stock PCM exactly")
    stock = native.to(engine.dev)
    response = band_response(len(stock)).to(engine.dev)
    levels = band_levels(stock, response)
    t = (torch.arange(mel.shape[-1], device=engine.dev) + .5) * HOP / SAMPLE_RATE
    interval = cue_bounds(item, anchors, len(stock) / SAMPLE_RATE)
    left, right = 0, 0
    if interval is not None:
        left = max(0, int(np.ceil(interval[0] * SAMPLE_RATE / HOP)))
        right = min(len(t), int(interval[1] * SAMPLE_RATE / HOP))
    inside = torch.zeros_like(t, dtype=torch.bool)
    inside[left:right] = True
    spoken = torch.zeros_like(t, dtype=torch.bool)
    for word in anchors.values():
        a, b = (bounds(word, clock) for clock in ("ctc", "whisper"))
        spoken |= (t >= min(a[0], b[0])) & (t <= max(a[1], b[1]))
    edges = protecting_frames(anchors, t, policy["word_margin_s"])
    weights = (~inside).float() + spoken.float() * policy["word_weight"] + edges.float() * policy["edge_weight"]
    projector = packet_projector(left, right)
    reference = None
    if projector is not None:
        projector = projector.to(engine.dev)
        reference = float(2 * torch.linalg.vector_norm(projector @ levels[0, left:right]))
        if reference < policy["min_stock_pulse_db"]:
            projector = None
    evidence = {"id": row["id"], "cue": item["cue"], "word_anchors": len(anchors), "cue_window_s": interval,
                "word_guard_frames": int(edges.sum()), "pulse_supervised": projector is not None,
                "stock_pulse_db": reference, "samples": len(stock)}
    return Example(evidence, mel, stock, windows, response, weights.repeat_interleave(HOP),
                   (left, right), projector, levels, reference)


def protected_error(audio, stock, weights):
    ratio = ((audio - stock).square() * weights).sum() / (stock.square() * weights).sum().clamp_min(1e-6)
    return (ratio + 1e-8).sqrt() - 1e-4


def waveform_objective(audio, example, policy, *, strength=1.):
    error = protected_error(audio, example.stock, example.lex_weights)
    if example.projector is None:
        return policy["pcm_weight"] * error, error.detach(), None
    left, right = example.cue_range
    bands = band_levels(audio, example.response)[:, left:right]
    stock_bands = example.stock_levels[:, left:right]
    measured = 2 * torch.linalg.vector_norm(example.projector @ bands[0])
    target = max(0., example.reference_pulse - strength * policy["pulse_reduction_db"])
    penalty = (measured - target).clamp_min(0) / 10.
    cue_loudness = (bands.mean(-1) - stock_bands.mean(-1)).abs().mean() / 10.
    cue_envelope = (bands[1] - stock_bands[1]).abs().mean() / 10.
    loss = (penalty + policy["pcm_weight"] * error + policy["cue_energy_weight"] * cue_loudness
            + policy["upper_envelope_weight"] * cue_envelope)
    return loss, error.detach(), measured.detach()


def objective(hift, model, example, policy):
    # Use the full sequence for gradient sharing. Replay later checks causal
    # prefix equivalence through the actual packet path.
    mel = apply_residual(model, example.mel, 1.)
    audio = render_with_excitation(hift, mel, example.windows, recompute=True)
    return waveform_objective(audio, example, policy)


def records(root, target_pin, roles):
    target = read_pinned(root / "context/summary.json", target_pin)
    panel = read_pinned(root / "panel.json", target["panel_sha256"])
    cohort = {row["id"]: row for row in panel if row["split"] == "fit"}
    catalog = word_catalog(root)
    if (not cohort.keys() == set(catalog) == {row["id"] for row in target["rows"]}
            or target["split"] != "fit"):
        raise ValueError("Use only the complete registered development cohort")
    if any(row["waveform_sha256"] != catalog[row["id"]]["waveform_sha256"] for row in target["rows"]):
        raise ValueError("Paired mel targets and independent word clocks must use the same original waveform")
    clocks = verified_word_clocks(root, catalog)
    return [
        (row, cohort[row["id"]], clocks[row["id"]][1])
        for row in target["rows"] if cohort[row["id"]]["partition"] in roles
    ], target


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    old_fit = read_pinned(args.previous / "fit/fit.json", args.previous_fit_sha256)
    archive, older = records(args.previous, old_fit["target_sha256"], ("optimize",))
    development, target = records(args.root, args.target_sha256, ("optimize", "calibration"))
    current_fit = [record for record in development if record[1]["partition"] == "optimize"]
    calibration = [record[0]["id"] for record in development if record[1]["partition"] == "calibration"]
    transcripts = [record[1]["text"].casefold() for record in archive + development]
    if len(transcripts) != len(set(transcripts)) or not calibration or not current_fit:
        raise ValueError("Keep optimization scripts disjoint from the current calibration scripts")
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    enrolled = read_pinned(args.previous / "render/source.json", older["source_sha256"])
    for name in ("upstream_commit", "audit_sha256", "voice_sha256"):
        if identity[name] != enrolled[name]:
            raise ValueError("Waveform teachers must have the same pinned Talker and voice")
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    groups = defaultdict(list)
    carry = [(args.previous, row) for row in archive] + [(args.root, row) for row in current_fit]
    for index, (root, (row, item, anchors)) in enumerate(carry, 1):
        example = make_example(engine, core.hift, row, item, anchors, root, policy)
        group = item["cue"] if example.projector is not None else "preserve"
        groups[group].append(example)
        print(f"prepared {index}/{len(carry)}", flush=True)
    if len(groups.keys() - {"preserve"}) < policy["min_cue_types"]:
        raise ValueError("Too few independently supported cue classes for a waveform fit")
    write_json(args.out / "anchor-audit.json", {
        "archived_optimize_count": len(archive), "fresh_optimize_count": len(current_fit),
        "calibration_count": len(calibration),
        "groups": {key: [row.evidence for row in examples] for key, examples in groups.items()},
    })

    seed = old_fit["models"]["guarded"]
    model = load_residual(verified_file(args.previous / "fit", seed["file"], seed["sha256"])).to(engine.dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["lr"])
    random = Random(policy["seed"])
    classes = sorted(groups)
    for step in range(1, policy["updates"] + 1):
        group = classes[(step - 1) % len(classes)]
        example = random.choice(groups[group])
        optimizer.zero_grad(set_to_none=True)
        loss, error, measured = objective(core.hift, model, example, policy)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite waveform gradient loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 5 == 0:
            delta = float(measured) - example.reference_pulse if measured is not None else None
            peak = torch.cuda.max_memory_reserved() // (1024 * 1024)
            print(f"waveform update {step}/{policy['updates']} loss {float(loss.detach()):.6f} "
                  f"pcm {float(error):.6f} pulse_delta_db {delta} peak_reserved_mib {peak}", flush=True)
    out = args.out / "waveform.safetensors"
    save_file({name: value.detach().cpu() for name, value in model.state_dict().items()}, out)
    write_json(args.out / "fit.json", {
        "scope": "Waveform-supervised causal mel correction through stock-excitation HiFT",
        "policy_sha256": args.policy_sha256, "panel_sha256": target["panel_sha256"],
        "target_sha256": args.target_sha256, "anchor_audit_sha256": digest(args.out / "anchor-audit.json"),
        "previous_fit_sha256": args.previous_fit_sha256, "previous_model_sha256": seed["sha256"],
        "calibration_ids": calibration, "strengths": policy["strengths"],
        "models": {"waveform": {"file": out.name, "sha256": digest(out)}},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "previous", "policy", "out", "model", "audit", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("policy-sha256", "target-sha256", "previous-fit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
