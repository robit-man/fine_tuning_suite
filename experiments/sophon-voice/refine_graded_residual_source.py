"""Refine graded residual control through native excitation and a frozen phone teacher."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock
from capture_native_word_mels import load_audited_engine
from fit_graded_native_delivery import prepare
from fit_graded_residual_gain import GAIN_LIMIT, GRADES, fitting_inputs, gain_mels, measure_delivery
from fit_talker_code_targets import emit
from native_hift_replay import pcm16_bytes, render_with_excitation
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import phone_teacher, posterior, retention_kl, word_phone_mask


def measured_audio(core, sample, base, residual, gain, *, gradient):
    mel = gain_mels(sample, base, residual, gain)
    audio = render_native_source(core.hift, mel, sample.hift_windows, recompute=gradient)
    shift, protection = measure_delivery(core, sample, mel, audio)
    return audio, shift, protection


def ordinal_loss(low, high, direction, scale):
    signed = direction / scale
    length = signed.square().sum().clamp_min(1e-6)
    first = ((low / scale) * signed).sum() / length
    adjacent = (((high - low) / scale) * signed).sum() / length
    return (F.relu(.08 - first) + F.relu(.08 - adjacent)) / 2, first, adjacent


def reference_phones(phone_model, row, raw, stride, field):
    bounds = [(round(24000 * item["native"]["start_s"]), round(24000 * item["native"]["end_s"]))
              for item in row[4]]
    if not bounds:
        return None
    intervals = torch.tensor(bounds, device=raw.device)
    stock = posterior(phone_model, raw)
    mask = word_phone_mask(len(stock), intervals, stride, field)
    if not mask.any():
        return None
    return mask, stock[mask]


def refine(args):
    parent = read_pinned(args.registration, args.registration_sha256)
    warm = read_pinned(args.initial / "summary.json", args.initial_sha256)
    weights = args.initial / "residual-gains.safetensors"
    if digest(weights) != warm["checkpoint_sha256"] or warm["registration_sha256"] != args.registration_sha256:
        raise ValueError("Use the verified gain checkpoint fitted on the same training registration")
    sources, identity = fitting_inputs(args, parent)
    if warm["voice_sha256"] != identity["voice_sha256"] or warm["audit_sha256"] != identity["audit_sha256"]:
        raise ValueError("The prior gain checkpoint uses a different original Talker or voice")
    styles, initial = warm["styles"], load_file(weights)["gain"]
    if (initial.ndim != 3 or initial.shape[:2] != (len(styles), len(GRADES)) or warm["grades"] != list(GRADES)
            or not initial.isfinite().all() or ((initial - 1.).abs() > GAIN_LIMIT + 1e-6).any()):
        raise ValueError("The warm gain array lies outside the registered residual configuration")
    engine, core = load_audited_engine(args, identity)
    prepare_native_source(core.hift)
    if core.m2.soft_g != 0 or core.adg is not None:
        raise ValueError("The refinement uses the original hard-code path")
    teacher = read_pinned(args.phones, args.phones_sha256)
    if teacher["repository"] != "OpenPronounce/wav2vec2-base-phones-en":
        raise ValueError("Use the independent frozen phone teacher for content retention")
    phones = phone_teacher(args.phones, teacher).cuda()
    stride, field = convolution_clock(phones.config.conv_kernel, phones.config.conv_stride)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "registered_training_cases": len(sources)})

    examples = []
    with torch.no_grad():
        for index, row in enumerate(sources, 1):
            sample = prepare(row[0], engine, core, *row[1:], measure_onsets=True)
            if sample is not None:
                _, base, residual = emit(core.m2, sample.frames, len(sample.code_reference))
                mel = torch.cat(sample.mels, dim=-1)
                recorded = render_with_excitation(core.hift, mel, sample.hift_windows)
                regenerated = render_native_source(core.hift, mel, sample.hift_windows)
                if pcm16_bytes(regenerated) != pcm16_bytes(recorded):
                    raise ValueError(f"Regenerated native source changed the zero-gain control for {sample.identifier}")
                evidence = reference_phones(phones, row, recorded, stride, field)
                if evidence is not None:
                    examples.append((sample, base, residual.T.contiguous(), evidence))
            print(f"prepared {index}/{len(sources)} eligible={len(examples)}", flush=True)
    if not examples or {sample.style for sample, *_ in examples} != {row[1]["style"] for row in sources}:
        raise ValueError("Each registered fitting direction needs independently supported phone anchors")
    if initial.shape[-1] != examples[0][1].shape[0]:
        raise ValueError("The warm gain width differs from the original residual path")

    angle = torch.nn.Parameter(torch.atanh(((initial.cuda() - 1.) / GAIN_LIMIT).clamp(-.99999, .99999)))
    optimizer = torch.optim.AdamW((angle,), lr=.016, foreach=False)
    scale = torch.tensor([3., 6.], device=angle.device)
    counts = Counter(sample.style for sample, *_ in examples)
    order = [(index, grade) for index in range(len(examples)) for grade in range(len(GRADES))]
    total = 2 * len(order)
    log = []
    for epoch in range(2):
        for index, grade in Random(identity["seed"] + epoch).sample(order, len(order)):
            sample, base, residual, (mask, stock_phones) = examples[index]
            style = styles.index(sample.style)
            gain = 1. + GAIN_LIMIT * angle[style, grade].tanh()
            with torch.no_grad():
                other = 1. + GAIN_LIMIT * angle[style, 1 - grade].tanh()
                _, mate, _ = measured_audio(core, sample, base, residual, other, gradient=False)
            audio, shift, protection = measured_audio(core, sample, base, residual, gain, gradient=True)
            low, high = (shift, mate) if grade == 0 else (mate, shift)
            ordered, first, adjacent = ordinal_loss(low, high, sample.targets[:, 1, :2], scale)
            endpoint = F.smooth_l1_loss(shift / scale, sample.targets[:, grade, :2] / scale)
            # Release the teacher graph before backpropagating through the streaming decoder.
            pcm = audio.detach().clone().requires_grad_(True)
            phones_loss = retention_kl(posterior(phones, pcm)[mask], stock_phones).clamp_min(0.)
            gradient, = torch.autograd.grad(phones_loss, pcm)
            del pcm
            acoustic = endpoint + .7 * ordered + .4 * protection + .03 * (gain - initial[style, grade].to(gain)).square().mean()
            if not (acoustic.isfinite() and gradient.isfinite().all()):
                raise ValueError(f"Nonfinite native waveform objective on {sample.identifier}")
            if not log:
                protected, = torch.autograd.grad(audio, angle, gradient, retain_graph=True)
                phone_norm = protected.norm().item()
                if not 0 < phone_norm < float("inf"):
                    raise ValueError("The phone loss must reach the learned residual gains")
                write_json(args.out / "phone-gradient.json", {"case": sample.identifier, "phone_gradient_norm": phone_norm})
            optimizer.zero_grad(set_to_none=True)
            weight = counts[sample.style] ** -.5
            torch.autograd.backward((acoustic, audio), (acoustic.new_tensor(weight), .30 * weight * gradient))
            norm = torch.nn.utils.clip_grad_norm_((angle,), 1., error_if_nonfinite=True)
            optimizer.step()
            log.append({"id": sample.identifier, "grade": GRADES[grade], "endpoint": endpoint.item(),
                        "first_step": first.item(), "second_step": adjacent.item(), "phone_kl": phones_loss.item(),
                        "phone_gradient_norm": gradient.norm().item(), "gain_gradient_norm": norm.item()})
            print(f"update {len(log)}/{total} {sample.identifier} {GRADES[grade]} phone_kl={phones_loss.item():.5f}", flush=True)
    if not any(row["phone_gradient_norm"] > 0 and row["gain_gradient_norm"] > 0 for row in log):
        raise ValueError("The independent waveform teacher did not differentiate the original residual route")
    output = args.out / "residual-gains.safetensors"
    save_file({"gain": (1. + GAIN_LIMIT * angle.detach().cpu().tanh()).contiguous()}, output)
    write_json(args.out / "summary.json", {
        **{key: warm[key] for key in ("registration_sha256", "original_registration_sha256",
                                     "additional_registration_sha256", "voice_sha256", "audit_sha256",
                                     "styles", "grades", "gain_limit")},
        "scope": "Frozen-code residual refinement through native-source PCM, paired ordering and independent phones",
        "initial_sha256": args.initial_sha256, "phone_teacher_sha256": args.phones_sha256,
        "checkpoint_sha256": digest(output), "updates": log, "training_cases": dict(counts),
        "stock_source_exact": len(examples), "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("original", "supplement", "registration", "initial", "phones", "audit", "model", "upstream", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    for key in ("registration-sha256", "initial-sha256", "phones-sha256", "gpu"):
        cli.add_argument(f"--{key}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    refine(cli.parse_args())
