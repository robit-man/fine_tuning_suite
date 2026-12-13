"""Verify a phonetic retention gradient on pinned training-only native Talker mels."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from compare_native_vocoder_energy import load_model, vocode
from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, apply_adapter, input_file


DIFFERENCE_STEPS = (0.0000125, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005)


def phone_teacher(path, receipt):
    from transformers import Wav2Vec2ForCTC

    model_dir = path.parent / "phone-model"
    for entry in receipt["files"]:
        file = model_dir / entry["name"]
        if file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"The phonetic teacher changed: {entry['name']}")
    config = read_pinned(model_dir / "preprocessor_config.json",
                         next(row["sha256"] for row in receipt["files"] if row["name"] == "preprocessor_config.json"))
    if config["sampling_rate"] != 16000 or config["do_normalize"] is not True:
        raise ValueError("Expected the pinned normalized 16 kHz phone teacher")
    return Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)


def posterior(model, signal):
    samples = resample(signal, 24000, 16000)
    samples = (samples - samples.mean()) / (samples.var(correction=0) + 1e-7).sqrt()
    return model(samples[None]).logits[0].float().log_softmax(dim=-1)


def common_descent(first, second):
    """Find the minimum-norm gradient in the two-objective convex hull."""
    difference = first - second
    denominator = difference.square().sum().clamp_min(torch.finfo(difference.dtype).tiny)
    first_weight = (-torch.sum(second * difference) / denominator).clamp(0, 1)
    return second + first_weight * difference


def phonetic_loss(model, decoder, original, stock, strengths):
    with torch.no_grad():
        target_log = posterior(model, stock)
        target_probability = target_log.exp()
        active = 1 - target_probability[:, model.config.pad_token_id]
        active = active / active.sum()

    def losses(direction):
        result = []
        for amount in strengths:
            predicted = posterior(model, decoder(original + amount * direction))
            frame_loss = F.kl_div(predicted, target_log, log_target=True, reduction="none").sum(dim=-1)
            result.append(frame_loss @ active)
        return torch.stack(result)

    return losses


def probe(model, decoder, original, stock, residual, strengths):
    if len(strengths) != 2 or not 0 < strengths[0] < strengths[1] or not residual.norm() > 0:
        raise ValueError("Use one nonzero frozen residual and two increasing positive strengths")
    losses = phonetic_loss(model, decoder, original, stock, strengths)
    candidate = residual.clone().requires_grad_(True)
    before = losses(candidate)
    # Keep the fitted frame support and its mean spectral level. Move along the
    # original correction's norm surface rather than weakening the whole command.
    support = residual.abs().amax(dim=0, keepdim=True).ne(0)
    tangents = []
    for index, value in enumerate(before):
        gradient, = torch.autograd.grad(value, candidate, retain_graph=index == 0)
        gradient = (gradient - gradient.mean(dim=0, keepdim=True)) * support
        tangents.append(gradient - (gradient * residual).sum() * residual / residual.square().sum())
    joint = common_descent(*tangents)
    norm = joint.norm()
    if not torch.isfinite(norm):
        raise ValueError("The phonetic objective did not give finite supported gradients")
    direction = joint * (residual.norm() / norm.clamp_min(torch.finfo(norm.dtype).tiny))

    def step(amount):
        moved = residual - amount * direction
        return moved * (residual.norm() / moved.norm())

    with torch.no_grad():
        expected = torch.stack([(tangent * direction).sum() for tangent in tangents])
        measured = []
        for epsilon in DIFFERENCE_STEPS:
            slope = (losses(step(-epsilon)) - losses(step(epsilon))) / (2 * epsilon)
            relative = (slope - expected).abs() / expected.abs().clamp_min(1e-8)
            measured.append({"step": epsilon, "slope": slope.tolist(), "relative_error": relative.tolist(),
                             "both_agree": bool((slope > 0).all() and (relative <= 0.2).all())})
        updated, after, chosen = residual, before.detach(), None
        if (expected > 0).all():
            for amount in (0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625):
                trial = step(amount)
                current = losses(trial)
                if (current < before).all():
                    updated, after, chosen = trial, current, amount
                    break
    result = {"before": before.detach().tolist(), "after": after.tolist(), "gradient_norm": float(norm),
              "finite_differences": measured, "gradient_prediction": expected.tolist(),
              "numerical_agreement": any(a["both_agree"] and b["both_agree"] for a, b in zip(measured, measured[1:])),
              "accepted_step": chosen,
              "residual_norm_ratio": float(updated.norm() / residual.norm()),
              "protected_frames": int((~support).sum()),
              "protected_frames_exact": bool(torch.equal(updated[:, ~support[0]], residual[:, ~support[0]]))}
    return result, updated


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise ValueError("Run this component probe on CPU")
    plan = read_pinned(args.registration, args.registration_sha256)
    audit, mels, admission, spectral, guard, adapter = (input_file(plan[name]) for name in
                                                       ("audit", "mels", "admission", "spectral", "guard", "adapter"))
    phone = phone_teacher(Path(plan["teacher"]["path"]), input_file(plan["teacher"]))
    torch.set_num_threads(3)
    if mels["mel_hop_samples"] != 480 or mels["sample_rate_hz"] != 24000 or guard["mels_sha256"] != plan["mels"]["sha256"]:
        raise ValueError("Expected the admitted original Talker training frames")
    by_id = {row["id"]: row for row in mels["rows"]}
    actors = defaultdict(list)
    for row in admission["rows"]:
        if row["admitted"]:
            actors[row["actor"]].append(by_id[row["id"]])
    if len(actors) != 2 or any(len(rows) < 2 for rows in actors.values()):
        raise ValueError("Expected at least two training-only cases from each admitted actor")
    cases = []
    for actor, eligible in sorted(actors.items()):
        ordered = sorted(eligible, key=lambda item: (item["mel_frames"], item["id"]))
        cases.extend((actor, row) for row in (ordered if args.targets else ordered[:2]))
    if args.targets:
        args.targets.mkdir(mode=0o700)
    checkpoint = Path(plan["adapter"]["path"]).parent / "spectral-residual.npz"
    if digest(checkpoint) != adapter["weights_sha256"] or adapter["admission_sha256"] != plan["admission"]["sha256"]:
        raise ValueError("The native spectral weights must match the training admission")
    with np.load(checkpoint, allow_pickle=False) as arrays:
        weights = smooth_spectral_weights({name: arrays[name] for name in ("coef", "bias")}, spectral["smoothing_mel_bins"])
    hift, source = load_model(args.upstream, audit, args.weights, seed=20261213)
    protect = WhisperVoicingGuard(guard)
    rows = []
    for index, (actor, case) in enumerate(cases, 1):
        path = Path(plan["mels"]["path"]).parent / case["file"]
        if digest(path) != case["sha256"]:
            raise ValueError("A selected training mel changed")
        original = torch.from_numpy(np.load(path, allow_pickle=False)).float()
        with torch.no_grad():
            stock, excitation = vocode(hift, source, original)

        def render(mel):
            return hift.decode(x=mel.unsqueeze(0), s=excitation, finalize=True).squeeze(0)

        with torch.no_grad():
            torch.testing.assert_close(render(original), stock, rtol=0, atol=0)
        residual = apply_adapter(original, weights, spectral["max_log_mel_delta"], spectral["inactive_log_mel_margin"],
                                 causal_floor=spectral["activity_floor_log_mel"], state=SpectralStreamState(), guard=protect) - original
        result, target = probe(phone, render, original, stock, residual, plan["strengths"])
        row = {"case": case["id"], "actor": actor, "mel_sha256": case["sha256"], **result}
        if args.targets:
            admitted = (result["numerical_agreement"] and result["protected_frames_exact"]
                        and abs(result["residual_norm_ratio"] - 1) <= 1e-6 and result["accepted_step"] is not None)
            output = args.targets / f"{case['id']}.npz"
            np.savez(output, original=residual.numpy(), target=(target if admitted else residual).numpy())
            row["training_target"] = {"file": output.name, "sha256": digest(output), "used_phone_update": admitted}
        rows.append(row)
        print(f"{index}/{len(cases)} verified phone-gradient case", flush=True)
    write_json(args.out, {"scope": "CPU phonetic posterior drift on original training mels, with stock HiFT excitation fixed",
                          "registration_sha256": args.registration_sha256, "strengths": plan["strengths"], "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "upstream", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--targets", type=Path, help="Capture checked teacher targets for all admitted training mels")
    run(parser.parse_args())
