"""Polish the causal mel residual on the original emitted PCM join schedule."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

from safetensors.torch import save_file
import torch
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock
from capture_native_word_mels import load_audited_engine
from fit_e2_native_waveform_projection import word_intervals
from fit_e2_packet_residual import load_residual
from fit_e2_packet_waveform import Example, make_example, protected_error, records, waveform_objective
from fit_e2_phase_phone_preservation import phone_cost
from fit_graded_emitted_repair import protected_optimizer_step
from fit_original_source_e2_residual import correct_mel
from fit_paired_whisper_mel import verified_file
from native_emitted_join_loss import JoinGuard, emitted_join_cost, prepare_join_guard
from native_hift_replay import render_with_excitation
from native_phone_supervision import (
    PhoneTimingTargets, confident_phone_cost, phone_teacher, phone_timing_cost, phone_timing_targets,
    posterior, word_phone_mask, word_phone_tail,
)
from score_e2_packet_lookahead import SAMPLE_RATE, bounds


ONSET_HOP = SAMPLE_RATE // 100
ONSET_WIDTH = 2 * ONSET_HOP


@dataclass
class OnsetEnvelope:
    frames: torch.Tensor
    stock_db: torch.Tensor


@dataclass
class PhoneReference:
    log_probs: torch.Tensor
    aligned: torch.Tensor
    timing: PhoneTimingTargets | None
    prefix_samples: int = 0


@dataclass
class Take:
    example: Example
    joins: JoinGuard | None
    seed_audio: torch.Tensor
    onset: OnsetEnvelope | None = None
    phones: tuple[PhoneReference, ...] = ()


def onset_envelope(audio, frames):
    windows = audio.unfold(0, ONSET_WIDTH, ONSET_HOP)[frames]
    detail = windows[:, 1:] - .97 * windows[:, :-1]
    power = torch.stack((windows.square().mean(-1), detail.square().mean(-1)))
    return 10. * (power + 1e-6).log10()


def prepare_onsets(stock, anchors):
    if not anchors:
        return None
    starts = [max(bounds(word, clock)[0] for clock in ("ctc", "whisper")) for word in anchors.values()]
    count = 1 + (len(stock) - ONSET_WIDTH) // ONSET_HOP
    centers = (torch.arange(count, device=stock.device) + 1) * ONSET_HOP / SAMPLE_RATE
    supported = (centers[:, None] - centers.new_tensor(starts)).abs().amin(dim=1) <= .04
    frames = supported.nonzero().flatten()
    return OnsetEnvelope(frames, onset_envelope(stock, frames)) if len(frames) else None


def onset_cost(audio, target):
    if target is None:
        return audio.new_zeros(())
    deviation = (onset_envelope(audio, target.frames) - target.stock_db).abs()
    return (deviation.mean() + deviation.quantile(.90)) / 20.


def prepare_phones(model, stock, anchors, margin, stride, field, *, prefix_samples=0):
    log_probs = posterior(model, pad(stock, (prefix_samples, 0)) if prefix_samples else stock)
    intervals = torch.tensor(word_intervals(anchors, len(stock), margin), dtype=torch.long, device=stock.device)
    aligned = word_phone_mask(len(log_probs), intervals.reshape(-1, 2), stride, field, prefix_samples=prefix_samples)
    timing = phone_timing_targets(log_probs, anchors, stride, field, model.config.pad_token_id,
                                  prefix_samples=prefix_samples)
    return PhoneReference(log_probs, aligned, timing, prefix_samples)


def phone_guard(audio, target, model, *, recompute, local_words=False):
    """Protect the stock phone distribution and local arrival times on original PCM."""
    if target is None:
        return audio.new_zeros(())
    if target.prefix_samples:
        audio = pad(audio, (target.prefix_samples, 0))
    estimate = (checkpoint(posterior, model, audio, use_reentrant=False)
                if recompute else posterior(model, audio))
    all_frames, tail, aligned = phone_cost(estimate, target.log_probs, target.aligned, .15)
    confidence = confident_phone_cost(estimate, target.log_probs, target.aligned, model.config.pad_token_id)
    timing = phone_timing_cost(estimate, target.timing) if target.timing is not None else 0.
    per_word = word_phone_tail(estimate, target.log_probs, target.timing) if local_words and target.timing else 0.
    return all_frames + .25 * tail + aligned + .5 * confidence + .5 * timing + .5 * per_word


def loss(hift, model, take, policy, phone_model, *, recompute):
    item = take.example
    mel = correct_mel(model, item.mel, 1.)
    audio = render_with_excitation(hift, mel, item.windows, recompute=recompute)
    waveform, _, _ = waveform_objective(audio, item, policy)
    boundary = emitted_join_cost(audio, take.joins, median_margin_db=policy["join_margin_db"])
    retention = protected_error(audio, take.seed_audio, item.lex_weights)
    onset = onset_cost(audio, take.onset)
    phonetic = audio.new_zeros(())
    if take.phones:
        phase_losses = [phone_guard(audio, target, phone_model, recompute=recompute, local_words=len(take.phones) > 1)
                        for target in take.phones]
        phonetic = torch.stack(phase_losses).amax()
    total = waveform + policy["join_weight"] * boundary + policy["seed_pcm_weight"] * retention
    total += policy.get("onset_weight", 0.) * onset + policy.get("phone_weight", 0.) * phonetic
    return total, boundary, onset, phonetic


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    phone_weight = policy.get("phone_weight", 0.)
    phone_phase_guard = policy.get("phone_phase_guard", False)
    if (not isfinite(phone_weight) or phone_weight < 0.
            or not (bool(phone_weight) == bool(args.phones) == bool(args.phones_sha256))):
        raise ValueError("Phone-protected fitting requires a positive phone weight and a pinned teacher receipt")
    if phone_phase_guard and not phone_weight:
        raise ValueError("The phone phase guard requires a phone-protected fitting policy")
    seed = read_pinned(args.seed_fit / "fit.json", args.seed_sha256)
    split = read_pinned(args.seed_fit / "split.json", seed["split_sha256"])
    targets = read_pinned(args.targets / "summary.json", seed["targets_sha256"])
    train_ids, validation_ids = (set(split[f"{label}_ids"]) for label in ("fit", "validation"))
    if (not train_ids or not validation_ids or train_ids & validation_ids
            or {row["id"] for row in targets["rows"]} != train_ids | validation_ids):
        raise ValueError("The waveform fit must preserve the disjoint optimizer split")
    if policy["updates"] != len(train_ids):
        raise ValueError("Run one complete optimizer epoch under the frozen waveform policy")

    registered = {row["id"]: row for row in targets["rows"]}
    inputs = []
    identity = None
    for archive, pin in targets["archives"]:
        root = Path(archive)
        cohort, receipt = records(root, pin, ("optimize",))
        source = read_pinned(root / "render/source.json", receipt["source_sha256"])
        voice_fields = ("voice_sha256", "upstream_commit", "audit_sha256")
        if identity is not None and any(source[field] != identity[field] for field in voice_fields):
            raise ValueError("All original excitation references must use the same audited Talker and voice")
        identity = source
        inputs.extend((root, *record) for record in cohort)
    if len(inputs) != len(registered) or {row["id"] for _, row, _, _ in inputs} != set(registered):
        raise ValueError("Use exactly the original optimizer speech for waveform fitting")

    engine, core = load_audited_engine(args, identity)
    hift = core.hift.eval().requires_grad_(False)
    model = load_residual(verified_file(args.seed_fit, seed["model"]["file"], seed["model"]["sha256"])).to(engine.dev)
    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"])
    phone_model = None
    offsets = ()
    if phone_weight:
        phone_model = phone_teacher(args.phones, read_pinned(args.phones, args.phones_sha256)).to(engine.dev)
        stride, field = convolution_clock(phone_model.config.conv_kernel, phone_model.config.conv_stride)
        offsets = (0, round(stride / 2 * SAMPLE_RATE / 16000)) if phone_phase_guard else (0,)
    args.out.mkdir(mode=0o700)
    (args.out / "split.json").write_bytes((args.seed_fit / "split.json").read_bytes())
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(inputs)})
    train, validation = [], []
    onset_weight = policy.get("onset_weight", 0.)
    with torch.no_grad():
        for index, (root, row, panel, anchors) in enumerate(inputs, 1):
            if registered[row["id"]]["waveform_sha256"] != row["waveform_sha256"]:
                raise ValueError("The original optimizer waveform differs from the feature pair")
            example = make_example(engine, hift, row, panel, anchors, root, policy)
            joins = prepare_join_guard(example.stock, example.windows, fixed_reference=True)
            reference = render_with_excitation(hift, correct_mel(model, example.mel, 1.), example.windows)
            onset = prepare_onsets(example.stock, anchors) if onset_weight else None
            phones = tuple(prepare_phones(phone_model, example.stock, anchors, policy["word_margin_s"], stride, field,
                                          prefix_samples=offset) for offset in offsets)
            (train if row["id"] in train_ids else validation).append(Take(example, joins, reference, onset, phones))
            print(f"prepared {index}/{len(inputs)}", flush=True)
    if onset_weight and not all(any(take.onset for take in partition) for partition in (train, validation)):
        raise ValueError("The fitting and validation partitions both need timed word onsets")
    timed_words = {name: [sum(take.phones[index].timing.words for take in subset if take.phones[index].timing)
                          for index in range(len(offsets))]
                   for name, subset in (("fit", train), ("validation", validation))}
    if phone_weight and not all(all(counts) for counts in timed_words.values()):
        raise ValueError("Each phone frame origin needs independently timed words in both partitions")

    @torch.no_grad()
    def validate(update):
        model.eval()
        metrics = zip(*(loss(hift, model, take, policy, phone_model, recompute=False) for take in validation))
        return {"update": update, **{key: mean(map(float, values)) for key, values in zip(
            ("objective", "boundary", "onset", "phonetic"), metrics, strict=True)}}

    def report_validation(row):
        print(f"validation {row['update']} objective {row['objective']:.6f} "
              f"boundary {row['boundary']:.6f} onset {row['onset']:.6f} phonetic {row['phonetic']:.6f}", flush=True)

    evaluations = [validate(0)]
    best = evaluations[0]
    report_validation(best)
    checkpoint = args.out / "residual.safetensors"
    save_file({key: tensor.cpu() for key, tensor in model.state_dict().items()}, checkpoint)
    Random(policy["seed"]).shuffle(train)
    gradient_info = None
    phone_gradient_info = None
    projected_steps = 0
    for update, take in enumerate(train, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, boundary, onset, phonetic = loss(hift, model, take, policy, phone_model, recompute=True)
        if not torch.isfinite(total):
            raise ValueError("The waveform objective must be finite")
        if gradient_info is None and float(boundary.detach()) > 0:
            gradient = torch.autograd.grad(boundary, parameters, retain_graph=True)
            norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
            if 0 < norm < float("inf"):
                gradient_info = {"id": take.example.evidence["id"], "update": update, "norm": norm}
                write_json(args.out / "join-gradient.json", gradient_info)
        if phone_model is not None:
            phone_gradient = torch.autograd.grad(phonetic, parameters, retain_graph=True)
            if phone_gradient_info is None:
                norm = sum(float(value.detach().square().sum()) for value in phone_gradient) ** .5
                if 0 < norm < float("inf"):
                    phone_gradient_info = {"id": take.example.evidence["id"], "update": update, "norm": norm}
                    write_json(args.out / "phone-gradient.json", phone_gradient_info)
        total.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        if phone_model is None:
            optimizer.step()
        else:
            projected_steps += int(protected_optimizer_step(optimizer, parameters, phone_gradient) > 0.)
        print(f"waveform update {update}/{len(train)} loss {float(total.detach()):.6f} "
              f"join {float(boundary.detach()):.6f} onset {float(onset.detach()):.6f} "
              f"phonetic {float(phonetic.detach()):.6f}", flush=True)
        if update in policy["validation_updates"]:
            row = validate(update)
            evaluations.append(row)
            baseline = evaluations[0]
            improved_onsets = not onset_weight or row["onset"] < baseline["onset"]
            improved_phones = not phone_weight or row["phonetic"] < baseline["phonetic"]
            if (row["objective"] < best["objective"] and row["boundary"] < baseline["boundary"]
                    and improved_onsets and improved_phones):
                best = row
                save_file({key: tensor.cpu() for key, tensor in model.state_dict().items()}, checkpoint)
            report_validation(row)
    if gradient_info is None:
        raise ValueError("The fixed join waveform loss never reached the causal model")
    if phone_weight and phone_gradient_info is None:
        raise ValueError("The aligned phone loss never reached the causal model through native PCM")
    write_json(args.out / "fit.json", {
        "scope": "Single-pass causal residual trained against original-source native PCM joins",
        "targets_sha256": seed["targets_sha256"], "split_sha256": seed["split_sha256"],
        "seed_fit_sha256": args.seed_sha256, "policy_sha256": args.policy_sha256,
        "model": {**seed["model"], "file": checkpoint.name, "sha256": digest(checkpoint)},
        "strengths": seed["strengths"], "updates": len(train), "selected_update": best["update"],
        "validation": evaluations, "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() // (1024 * 1024),
        "phonetic_supervision": {"teacher_sha256": args.phones_sha256, "projected_steps": projected_steps,
                                 "timed_words": {name: counts[0] if counts else 0 for name, counts in timed_words.items()},
                                 "prefix_samples": offsets, "timed_words_by_origin": timed_words},
        "onset_support": {name: {"clips": sum(take.onset is not None for take in subset),
                                  "frames": sum(len(take.onset.frames) for take in subset if take.onset is not None)}
                          for name, subset in (("fit", train), ("validation", validation))},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("targets", "seed-fit", "policy", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    for argument in ("seed-sha256", "policy-sha256", "gpu"):
        parser.add_argument(f"--{argument}", required=True)
    parser.add_argument("--phones", type=Path, help="Frozen phone encoder receipt for a policy with phone_weight")
    parser.add_argument("--phones-sha256", help="SHA-256 of the phone encoder receipt")
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
