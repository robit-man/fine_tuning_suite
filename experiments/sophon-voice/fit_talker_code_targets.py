"""Test bounded human-code supervision on the original Talker frame interface."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from fit_e2_reference_residual import (
    code_conditioning, human_features, load_enrollment, load_frozen_decoder,
    qualified_inputs, render_codes, write_waveform,
)
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from prepare_talker_codec_alignment import emitted_codes


ARMS = ("resized_talker", "code_fit", "code_residual_fit")
LEXICAL_ARMS = ("resized_talker", "matched_code_control", "margin_code_fit", "margin_residual_fit")


def native_windows(length, lookahead):
    """Use the original Render.ad_need window widths and initial lookahead."""
    for first in range(0, length, 2):
        last = min(first + 2, length)
        end = min(length, last + (min(1, lookahead) if first < 6 else lookahead))
        yield max(0, end - 30), end, first, last


def warp_frames(frames, positions, expected):
    clock = torch.as_tensor(positions, dtype=frames.dtype, device=frames.device)
    if (clock.shape != (expected,) or not torch.isfinite(clock).all() or torch.any(clock.diff() < 0)
            or clock[0] < 0 or clock[-1] > len(frames) - 1):
        raise ValueError("expected a monotone native frame clock within the admitted signal")
    start = clock.long()
    stop = (start + 1).clamp(max=len(frames) - 1)
    return torch.lerp(frames[start], frames[stop], (clock - start)[:, None])


def emit(adapter, frames, count):
    windows = tuple(native_windows(len(frames), adapter.ad.la))
    sizes = defaultdict(list)
    kept = torch.arange(len(frames) * 4, device=frames.device) % 26 != 25
    for i, window in enumerate(windows):
        sizes[window[1] - window[0]].append((i, window))
    outputs = [None] * len(windows)
    for group in sizes.values():
        for batch in range(0, len(group), 8):
            part = group[batch:batch + 8]
            vectors = torch.stack([frames[start:stop] for _, (start, stop, _, _) in part])
            logits, conditioning, residual = adapter(vectors)
            for j, (index, (start, _, first, last)) in enumerate(part):
                local = slice(4 * (first - start), 4 * (last - start))
                mel = slice(local.start * 2, local.stop * 2)
                mask = kept[first * 4:last * 4]
                outputs[index] = (logits[j, :, local].T[mask], conditioning[j, :, mel][:, mask.repeat_interleave(2)],
                                  residual[j, mel, :][mask.repeat_interleave(2)])
    codes, mu, detail = zip(*outputs, strict=True)
    return torch.cat(codes)[:count], torch.cat(mu, dim=-1)[:, :2 * count], torch.cat(detail)[:2 * count]


def code_margins(logits, labels):
    top_scores, top_labels = logits.topk(2, dim=-1)
    rivals = torch.where(top_labels[:, 0] == labels, top_scores[:, 1], top_scores[:, 0])
    return logits.gather(1, labels[:, None]).squeeze(1) - rivals


def fit(adapter, anchor, scale, labels, target, steps, rate, residual_weight, *, code_weights=None, code_margin=None,
        initial=None, frame_mask=None, protected_codes=None):
    if code_weights is not None and (code_weights.shape != labels.shape or code_weights.device != labels.device
                                     or not torch.isfinite(code_weights).all() or (code_weights <= 0).any()):
        raise ValueError("codec target weights must be finite positive values on the target frame grid")
    if frame_mask is not None and (frame_mask.dtype != torch.bool or frame_mask.shape != anchor.shape[:1]
                                   or frame_mask.device != anchor.device or not torch.any(frame_mask)):
        raise ValueError("frame updates need a nonempty Boolean mask on the native frame grid")
    if protected_codes is not None and (protected_codes.dtype != torch.bool or protected_codes.shape != labels.shape
                                       or protected_codes.device != labels.device or not torch.any(protected_codes)
                                       or torch.all(protected_codes)):
        raise ValueError("protected codes need a Boolean mask with supervised and retained positions")
    residual_mask = (protected_codes.repeat_interleave(2)
                     if protected_codes is not None and residual_weight else None)
    if residual_mask is not None:
        if target is None or target.shape[0] != len(residual_mask):
            raise ValueError("protected acoustic residual must match the native mel grid")
        target = target[residual_mask]
    normalizer = code_weights.sum() if code_weights is not None else None
    adjustment = torch.zeros_like(anchor)
    if initial is not None:
        if initial.shape != anchor.shape or not torch.isfinite(initial).all():
            raise ValueError("warm-start frames must match the native anchor")
        normalized = (initial - anchor) / (1.5 * scale)
        if (normalized.abs() > 1.0001).any():
            raise ValueError("warm-start frames exceed the native adjustment budget")
        adjustment = normalized.clamp(-.999999, .999999).atanh()
    adjustment.requires_grad_(True)
    optimizer = torch.optim.Adam([adjustment], lr=rate)
    best = None
    fitted = None
    for step in range(steps + 1):
        optimizer.zero_grad()
        local = 1.5 * adjustment.tanh()
        frames = anchor + scale * local
        if frame_mask is not None:
            local = local.masked_fill(~frame_mask[:, None], 0.)
            frames = torch.where(frame_mask[:, None], frames, anchor)
        logits, _, detail = emit(adapter, frames, len(labels))
        if code_margin is None:
            errors = 0
            token_losses = F.cross_entropy(logits, labels, reduction="none")
        else:
            margins = code_margins(logits, labels)
            errors = int((logits.detach().argmax(-1) != labels).sum())
            token_losses = (code_margin - margins).clamp_min(0).square()
        loss = token_losses.mean() if code_weights is None else (token_losses * code_weights).sum() / normalizer
        if residual_weight:
            measured = detail if residual_mask is None else detail[residual_mask]
            loss = loss + residual_weight * F.mse_loss(measured, target)
        loss = loss + .02 * local.square().mean()
        value = float(loss.detach())
        if protected_codes is not None:
            mismatch = logits.detach().argmax(-1) != labels
            score = int(mismatch[protected_codes].sum()), int(mismatch[~protected_codes].sum()), value
        else:
            score = errors, value
        if torch.isfinite(loss.detach()) and (best is None or score < best):
            best, fitted = score, frames.detach().clone()
        if step < steps:
            loss.backward()
            if adjustment.grad is None or not torch.isfinite(adjustment.grad).all():
                raise RuntimeError("invalid conditioning gradient")
            optimizer.step()
    if fitted is None:
        raise RuntimeError("no finite Talker frame fit")
    return fitted


def run(args):
    corpus, items = qualified_inputs(args)
    corpus_path = Path(json.loads((args.hift_reference / "renders/run.json").read_bytes())["corpus"])
    enrollments = load_enrollment(args.enrollment_selection, corpus_path, items)
    pairs = json.loads(args.pairs.read_bytes())
    if [pair["human_recording"] for pair in pairs] != [row["id"] for row, _ in items]:
        raise ValueError("matched Talker transcript order changed")
    capture = {row["id"]: row for row in json.loads(args.capture_summary.read_bytes())["rows"]}
    saved = {row["id"]: row for row in map(json.loads, (args.centroid_fit / "waveforms.jsonl").read_text().splitlines())}
    warm_start = None
    if args.warm_start is not None:
        ledger = args.warm_start / "waveforms.jsonl"
        verify(ledger, args.warm_start_sha256)
        warm_start = {row["id"]: row for row in map(json.loads, ledger.read_text().splitlines())}
        if set(warm_start) != {row["id"] for row, _ in items}:
            raise ValueError("warm-start ledger differs from the frozen diagnostic panel")
    adapter, decoder, speaker, hift, _, stream_type, prompt_cache, clone = load_frozen_decoder(args)
    with safe_open(args.snapshot / "talker220/model.safetensors", framework="pt", device="cpu") as tensors:
        scale = tensors.get_tensor("sd").float().cuda()
    if scale.shape != (5120,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid pinned Talker normalization")
    args.out.mkdir(mode=0o700)
    arms = LEXICAL_ARMS if args.lexical_diagnostic else ARMS
    residual_weight = .15 if args.lexical_diagnostic else 1.
    plan = {"scope": "offline fitting of Talker frames against measured human codes and an optional fitted acoustic residual",
            "cases": [row["id"] for row, _ in items], "arms": list(arms), "sample_rate_hz": SAMPLE_RATE,
            "mel_hop_samples": HOP, "gpu_uuid": args.gpu, "steps": args.steps, "seed": args.seed, "rate": args.rate,
            "decoder_steps": 2, "model_revision": args.snapshot.name, "upstream_revision": args.upstream_revision,
            "residual_weight": residual_weight, "inputs_sha256": sha256(args.inputs)}
    if args.lexical_diagnostic:
        plan["code_margin"] = 1.
    if warm_start is not None:
        plan["warm_start_sha256"] = args.warm_start_sha256
        plan["residual_target"] = "zero"
    (args.out / "run.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (args.out / "waveforms.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for index, (pair, (row, reference)) in enumerate(zip(pairs, items, strict=True), 1):
            identifier = row["id"]
            original = Path(pair["native_latent_file"])
            human = Path(pair["human_features"])
            residual_fit = args.centroid_fit / f"{identifier}-fit.safetensors"
            verify(original, pair["native_latent_sha256"])
            verify(human, pair["human_features_sha256"])
            verify(residual_fit, saved[identifier]["features_sha256"])
            native = load_file(original, device="cuda")["frames"].float()
            if list(map(list, native_windows(len(native), adapter.ad.la))) != capture[pair["id"]]["native_adapter_plans"]:
                raise ValueError("native schedule differs from the original captured windows")
            ground = load_file(human, device="cuda")
            correction = load_file(residual_fit, device="cuda")
            labels = ground["speech_token"].flatten().long()
            target = ground["speech_feat"].squeeze(0).T
            if not torch.equal(labels, correction["codes"].flatten()) or labels.numel() != pair["target_codes"]:
                raise ValueError("human codec and acoustic residual targets differ")
            desired = correction["residual"].squeeze(0).T.contiguous()
            if not (labels.numel() <= emitted_codes(pair["target_frames"]) < labels.numel() + 4
                    and desired.shape == (2 * labels.numel(), 80)):
                raise ValueError("target frames or acoustic rows violate the native cadence")
            anchor = F.interpolate(native.T[None], size=pair["target_frames"], mode="linear", align_corners=True)[0].T.contiguous()
            initial = None
            residual_target = desired
            if warm_start is not None:
                previous = warm_start[identifier]["arms"]["code_residual_fit"]
                previous_frames = args.warm_start / f"{identifier}-code_residual_fit.safetensors"
                verify(previous_frames, previous["fitted_sha256"])
                initial = load_file(previous_frames, device="cuda")["frames"].float()
                residual_target = torch.zeros_like(desired)
            with torch.no_grad():
                _, prompt_voice = human_features(corpus, reference, args.frontend, clone.from_clip)
                prompt, prompt_mel, _ = code_conditioning(prompt_voice, adapter)
                vectors = []
                for item in enrollments[identifier]:
                    _, ref = human_features(corpus, item, args.frontend, clone.from_clip)
                    vectors.append(F.normalize(ref["embedding"].cuda().float(), dim=-1))
                identity = speaker(F.normalize(torch.stack(vectors).mean(dim=0), dim=-1))
            source = corpus / row["audio"]["path"]
            controls = {}
            for label in arms:
                start = perf_counter()
                fitted = anchor
                if label not in ("resized_talker", "matched_code_control"):
                    fitted = fit(adapter, anchor, scale, labels, residual_target, args.steps, args.rate,
                                 residual_weight if label.endswith("residual_fit") else 0.,
                                 code_margin=plan.get("code_margin"), initial=initial)
                with torch.no_grad():
                    if label == "matched_code_control":
                        mu, _, _ = code_conditioning(ground, adapter)
                        mu = mu.squeeze(0)
                        detail = torch.zeros_like(desired)
                        code_exact = labels.numel()
                    else:
                        logits, mu, detail = emit(adapter, fitted, len(labels))
                        code_exact = int((logits.argmax(-1) == labels).sum())
                    prompt_cache.clear()
                    stream = stream_type(decoder, prompt, prompt_mel, identity, ch=16, left=12, nt=2, cfg=0)
                    mel = render_codes(stream, mu.unsqueeze(0))
                    torch.cuda.manual_seed(args.seed + index)
                    waveform, _ = hift.inference(mel, finalize=True)
                    wav = args.out / f"{identifier}-{label}.wav"
                    controls[label] = {**write_waveform(wav, waveform, target.shape[-1]),
                                       "source_log_mel_mae": (target - mel).abs().mean().item(),
                                       "code_exact": code_exact,
                                       "code_count": labels.numel(), "residual_mae": (desired - detail).abs().mean().item(),
                                       "residual_rms": detail.square().mean().sqrt().item(),
                                       "normalized_delta_rms": ((fitted - anchor) / scale).square().mean().sqrt().item(),
                                       "render_s": perf_counter() - start}
                if label not in ("resized_talker", "matched_code_control"):
                    path = args.out / f"{identifier}-{label}.safetensors"
                    save_file({"frames": fitted.cpu().contiguous()}, path)
                    controls[label]["fitted_sha256"] = sha256(path)
                if index == 1 and label == "resized_talker":
                    (args.out / "ready").touch()
            witness = {"id": identifier, "speaker": row["speaker_id"], "reference": row["text_verbatim"],
                       "source": str(source), "source_sha256": row["audio"]["sha256"], "source_samples": row["audio"]["frames"],
                       "arms": controls}
            print(json.dumps(witness, ensure_ascii=False), file=ledger)
            print(f"{index}/{len(items)} {identifier} " + json.dumps({k: v["code_exact"] for k, v in controls.items()}), flush=True)
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "upstream", "snapshot", "frontend", "hift-reference", "selection", "enrollment-selection",
                 "pairs", "capture-summary", "centroid-fit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rate", type=float, default=.055)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--lexical-diagnostic", action="store_true",
                        help="compare margin-supervised native frames with an exact human-code control")
    parser.add_argument("--warm-start", type=Path, help="prior joint-fit render directory for zero-residual supervision")
    parser.add_argument("--warm-start-sha256", help="digest of the prior render directory's waveform ledger")
    args = parser.parse_args()
    if not 1 <= args.steps <= 96 or not 0 < args.rate <= .2 or args.memory_mib < 1:
        parser.error("invalid fit budget")
    if bool(args.warm_start) != bool(args.warm_start_sha256) or (args.warm_start and not args.lexical_diagnostic):
        parser.error("a warm start requires its ledger digest and the lexical diagnostic")
    run(args)


if __name__ == "__main__":
    main()
