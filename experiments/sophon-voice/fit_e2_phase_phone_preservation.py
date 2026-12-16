"""Distill alternate E2 context into a causal correction with continuous speech supervision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock
from capture_native_word_mels import load_audited_engine
from fit_e2_native_waveform_projection import optimizer_epoch, word_error, word_intervals
from fit_e2_packet_residual import BANDS, Example as MelExample, apply_residual, fit, load_residual, low_mel_db, protecting_frames
from fit_e2_packet_waveform import Example, make_example, records, waveform_objective
from fit_paired_whisper_mel import verified_file
from native_emitted_join_loss import JoinGuard, emitted_join_cost, emitted_joins, prepare_join_guard
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from native_phone_supervision import (
    PhoneTimingTargets, extra_phone_cost, phone_teacher, phone_timing_cost, phone_timing_targets, posterior, word_phone_mask,
)
from render_e2_packet_lookahead import low_band_residual
from replay_e2_packet_edges import blend_packet_edges
from replay_e2_packet_residual import replay_packetwise
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, cue_bounds, packet_modulation
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import _wav


@dataclass
class Take:
    example: Example
    intervals: torch.Tensor
    phones: torch.Tensor
    timed: torch.Tensor
    joins: JoinGuard | None
    timing: PhoneTimingTargets | None
    blank_frames: torch.Tensor | None


def phone_cost(estimate, target, timed, tail_fraction):
    """Retain full-utterance phonetics as well as the supervised words."""
    if estimate.shape != target.shape or timed.shape != estimate.shape[:1]:
        raise ValueError("Keep the original phone and timed-word sample clocks")
    divergence = F.kl_div(estimate, target, log_target=True, reduction="none").sum(dim=-1).clamp_min(0.)
    count = max(1, round(len(divergence) * tail_fraction))
    tail = divergence.topk(count).values.mean()
    within_words = (divergence * timed).sum() / timed.sum().clamp_min(1)
    return divergence.mean(), tail, within_words


def seed_examples(root, origin, paired, rows, policy):
    index = {row["id"]: row for row in paired["rows"]}
    if index.keys() != {row["id"] for row, _, _ in rows} or paired["origins"] != [0, 8]:
        raise ValueError("Seed from the complete fitting-only paired origin measurements")
    examples = []
    for row, item, anchors in rows:
        trace = index[row["id"]]
        if trace["waveform_sha256"] != row["waveform_sha256"]:
            raise ValueError("Alternate context and exact stock mel must describe the same utterance")
        stock = load_file(verified_file(root / "context", row["file"], row["sha256"]))["stock"]
        paired_mel = load_file(verified_file(origin / "context", trace["file"], trace["sha256"]))
        alternate = stock + (paired_mel["mel_8"] - paired_mel["mel_0"])
        target = low_band_residual(stock[None], blend_packet_edges(stock[None], alternate[None], 4), BANDS)[0]
        target = stock.lerp(target, policy["teacher_strength"])
        time = (torch.arange(stock.shape[-1]) + .5) * HOP / SAMPLE_RATE
        preserve = protecting_frames(anchors, time, policy["word_margin_s"])
        window = cue_bounds(item, anchors, stock.shape[-1] * HOP / SAMPLE_RATE)
        learn = torch.zeros_like(preserve)
        improvement = None
        if window:
            before = packet_modulation(low_mel_db(stock), *window)
            after = packet_modulation(low_mel_db(target), *window)
            if before is not None and after is not None:
                improvement = before - after
                if before >= policy["min_stock_pulse_db"] and improvement >= policy["teacher_improvement_db"]:
                    learn = (time >= window[0]) & (time < window[1]) & ~preserve
        delta = (target[:BANDS] - stock[:BANDS]).clamp(-policy["bound"], policy["bound"])
        examples.append(MelExample({"id": row["id"], "cue": item["cue"],
                                    "teacher_improvement_db": improvement,
                                    "teacher_frames": int(learn.sum()), "guard_frames": int(preserve.sum())},
                                   stock, delta, learn, preserve))
    if not any(example.learn.any() for example in examples):
        raise ValueError("No independently bounded cue had a supported alternate-origin target")
    return examples


def reference_example(engine, hift, path, item, anchors, root, policy):
    example = make_example(engine, hift, path, item, anchors, root, policy)
    actual = render_native_source(hift, example.mel, example.windows)
    if pcm16_bytes(actual) != pcm16_bytes(example.stock):
        raise ValueError("The native-excitation route must reproduce stock PCM before learning")
    return example


def fitting_corpus(args, original, identity):
    """Admit only the verified optimizer rows and keep calibration partitioned."""
    primary = args.root.resolve()
    if args.fitting_inventory is None:
        return [(primary, row, item, anchors) for row, item, anchors in original]

    inventory = read_pinned(args.fitting_inventory, args.fitting_inventory_sha256)
    fields = ("audit_sha256", "voice_sha256", "upstream_commit", "weight_storage")
    if inventory["identity"] != {field: identity[field] for field in fields}:
        raise ValueError("The expanded inventory must use the original native conditioning and engine")
    expected = {(Path(item["source"]).resolve(), item["id"]): item for item in inventory["rows"]}
    if len(expected) != len(inventory["rows"]):
        raise ValueError("The fitting inventory contains duplicate source rows")
    reserved = set()
    actual = {}
    for source in inventory["sources"]:
        root = Path(source["root"]).resolve()
        pin = source["target_sha256"]
        if root == primary and pin != args.target_sha256:
            raise ValueError("The primary optimizer source must match the paired E2 fit")
        if digest(root / "clock-evidence.sha256") != source["word_clocks_sha256"]:
            raise ValueError("An expanded source word clock changed")
        fitting, capture = records(root, pin, ("optimize",))
        archive_identity = read_pinned(root / "render/source.json", capture["source_sha256"])
        if inventory["identity"] != {field: archive_identity[field] for field in fields}:
            raise ValueError("An added fitting source uses a different voice or engine")
        if capture["panel_sha256"] != source["panel_sha256"] or len(fitting) != source["fit_rows"]:
            raise ValueError("An expanded source changed its admitted optimizer partition")
        panel = read_pinned(root / "panel.json", source["panel_sha256"])
        reserved.update(transcript_digest(item["text"]) for item in panel
                        if (item["split"], item["partition"]) != ("fit", "optimize"))
        for row, item, anchors in fitting:
            key = root, row["id"]
            if key in actual:
                raise ValueError("An expanded source is repeated")
            actual[key] = root, row, item, anchors
    if actual.keys() != expected.keys() or not {row["id"] for row, _, _ in original} <= {
        key for root, key in actual if root == primary
    }:
        raise ValueError("Require the entire verified expanded and primary optimizer inventory")

    seen = set()
    for key, (_, row, item, anchors) in actual.items():
        admitted = expected[key]
        text = transcript_digest(item["text"])
        if text in reserved or text in seen:
            raise ValueError("Expanded optimizer transcripts must be distinct from each other and from all reserves")
        if (text, row["waveform_sha256"], row["sha256"], len(anchors)) != (
            admitted["transcript_sha256"], admitted["waveform_sha256"], admitted["mel_sha256"], admitted["timed_words"]
        ):
            raise ValueError("An expanded optimizer transcript, waveform, mel or alignment changed")
        seen.add(text)
    return [actual[key] for key in expected]


def loss_inputs(engine, hift, phone_model, corpus, teacher_info, policy):
    stride, field = convolution_clock(phone_model.config.conv_kernel, phone_model.config.conv_stride)
    groups = defaultdict(list)
    for i, (root, row, item, anchors) in enumerate(corpus, 1):
        with torch.no_grad():
            example = reference_example(engine, hift, row, item, anchors, root, policy)
            target = posterior(phone_model, example.stock)
            spans = word_intervals(anchors, len(example.stock), policy["word_margin_s"])
            intervals = torch.tensor(spans, dtype=torch.long, device=engine.dev).reshape(-1, 2)
            timed = word_phone_mask(len(target), intervals, stride, field)
            joins = None
            if policy.get("emitted_join_weight", 0.):
                joins = prepare_join_guard(example.stock, example.windows,
                                           fixed_reference=policy.get("fixed_join_reference", False))
            timing = None
            if policy.get("phone_timing_weight", 0.):
                timing = phone_timing_targets(target, anchors, stride, field, phone_model.config.pad_token_id)
            blank_frames = None
            if policy.get("extra_phone_weight", 0.):
                mask = ~timed & (target[:, phone_model.config.pad_token_id].exp() >= .8)
                if mask.any():
                    blank_frames = mask
        example.evidence.update(teacher_info.get((root, row["id"]), {}), source=str(root),
                                phone_frames=len(target), timed_phone_frames=int(timed.sum()))
        if joins is not None:
            example.evidence["protected_emitted_joins"] = len(joins.centers)
        if timing is not None:
            example.evidence["timed_phone_words"] = timing.words
        if blank_frames is not None:
            example.evidence["stock_blank_guard_frames"] = int(blank_frames.sum())
        groups[item["cue"] if example.projector is not None else "preserve"].append(
            Take(example, intervals, target, timed, joins, timing, blank_frames))
        print(f"prepared {i}/{len(corpus)} {row['id']}", flush=True)
    if len(groups.keys() - {"preserve"}) < policy["min_cue_types"]:
        raise ValueError("Waveform training needs several supported cue types")
    return groups


def training_gains(policy):
    gains = tuple(policy.get("training_gains", (1.,)))
    if not gains or any(not isfinite(gain) or not 0. < gain <= 1. for gain in gains) or len(set(gains)) != len(gains):
        raise ValueError("Training gains must be distinct and in (0, 1]")
    if policy["wave_epochs"] % len(gains):
        raise ValueError("Train each utterance for a complete cycle of all gains")
    return gains


def fit_waveform(model, engine, hift, phones, groups, policy, out):
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["wave_lr"])
    random = Random(policy["seed"])
    takes = sum(len(group) for group in groups.values())
    total = policy["wave_epochs"] * takes
    step = 0
    join_proof = None
    timing_proof = None
    blank_proof = None
    join_weight = policy.get("emitted_join_weight", 0.)
    timing_weight = policy.get("phone_timing_weight", 0.)
    extra_weight = policy.get("extra_phone_weight", 0.)
    gains = training_gains(policy)
    offsets = {(take.example.evidence["source"], take.example.evidence["id"]): i
               for i, take in enumerate(take for group in groups.values() for take in group)}
    counts = Counter()
    for epoch in range(policy["wave_epochs"]):
        for take in optimizer_epoch(groups, random):
            example = take.example
            strength = gains[(epoch + offsets[example.evidence["source"], example.evidence["id"]]) % len(gains)]
            optimizer.zero_grad(set_to_none=True)
            corrected = apply_residual(model, example.mel, strength)
            pcm = render_native_source(hift, corrected, example.windows, recompute=True)
            phone_probs = checkpoint(lambda signal: posterior(phones, signal), pcm, use_reentrant=False)
            all_frames, tail, aligned = phone_cost(phone_probs, take.phones, take.timed, policy["phone_tail_fraction"])
            waveform, error, pulse = waveform_objective(pcm, example, policy, strength=strength)
            worst_word = word_error(pcm, example.stock, take.intervals, policy["worst_words"])
            phonetic = all_frames + tail + aligned
            if step == 0:
                gradient = torch.autograd.grad(phonetic, tuple(model.parameters()), retain_graph=True)
                norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
                if not 0. < norm < float("inf"):
                    raise ValueError("Phone loss must send a finite nonzero gradient through native-excitation PCM")
                write_json(out / "phone-gradient.json", {"id": example.evidence["id"], "gradient_norm": norm,
                                                         "phone_frames": len(take.phones),
                                                         "timed_phone_frames": int(take.timed.sum())})
                del gradient
            loss = waveform + policy["phone_weight"] * phonetic + policy["word_weight_loss"] * worst_word
            join_loss = None
            if take.joins is not None:
                join_loss = emitted_join_cost(pcm, take.joins)
                if join_proof is None and float(join_loss.detach()) > 0.:
                    gradient = torch.autograd.grad(join_loss, tuple(model.parameters()), retain_graph=True)
                    norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
                    if not 0. < norm < float("inf"):
                        raise ValueError("The emitted-join loss must reach trainable weights through native PCM")
                    join_proof = out / "join-gradient.json"
                    write_json(join_proof, {"id": example.evidence["id"], "update": step + 1,
                                          "gradient_norm": norm, "protected_joins": len(take.joins.centers)})
                    del gradient
                loss = loss + join_weight * join_loss
            timing_loss = None
            if take.timing is not None:
                timing_loss = phone_timing_cost(phone_probs, take.timing)
                if timing_proof is None:
                    gradient = torch.autograd.grad(timing_loss, tuple(model.parameters()), retain_graph=True)
                    norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
                    if not 0. < norm < float("inf"):
                        raise ValueError("Word timing supervision must reach the native waveform correction")
                    timing_proof = out / "timing-gradient.json"
                    write_json(timing_proof, {"id": example.evidence["id"], "update": step + 1,
                                            "gradient_norm": norm, "aligned_words": take.timing.words})
                    del gradient
                loss = loss + timing_weight * timing_loss
            extra_loss = None
            if take.blank_frames is not None:
                extra_loss = extra_phone_cost(phone_probs, take.phones, take.blank_frames, phones.config.pad_token_id,
                                              policy["phone_tail_fraction"])
                if blank_proof is None and float(extra_loss.detach()) > 0.:
                    gradient = torch.autograd.grad(extra_loss, tuple(model.parameters()), retain_graph=True)
                    norm = sum(float(value.detach().square().sum()) for value in gradient) ** .5
                    if not 0. < norm < float("inf"):
                        raise ValueError("Stock blank preservation must reach the native waveform correction")
                    blank_proof = out / "blank-gradient.json"
                    write_json(blank_proof, {"id": example.evidence["id"], "update": step + 1, "gain": strength,
                                            "gradient_norm": norm, "protected_frames": int(take.blank_frames.sum())})
                    del gradient
                loss = loss + extra_weight * extra_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite phase and phonetic waveform objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            counts[strength] += 1
            pulse_delta = float(pulse) - example.reference_pulse if pulse is not None else None
            peak = torch.cuda.max_memory_reserved() // (1024 * 1024)
            print(f"update {step}/{total} gain {strength} loss {float(loss.detach()):.6f} "
                  f"phone {float(phonetic.detach()):.6f} pcm {float(error):.6f} "
                  f"pulse_delta_db {pulse_delta} join_loss {float(join_loss.detach()) if join_loss is not None else None} "
                  f"timing_loss {float(timing_loss.detach()) if timing_loss is not None else None} "
                  f"extra_phone_loss {float(extra_loss.detach()) if extra_loss is not None else None} "
                  f"peak_reserved_mib {peak}", flush=True)
    if join_weight and join_proof is None:
        raise ValueError("No emitted-join loss produced a measured training gradient")
    if timing_weight and timing_proof is None:
        raise ValueError("No word timing target produced a measured training gradient")
    if extra_weight and blank_proof is None:
        raise ValueError("No stock blank target produced a measured training gradient")
    return total, join_proof, timing_proof, blank_proof, counts


@torch.no_grad()
def calibrate(args, model, engine, hift, corpus, target, policy):
    root = args.out / "calibration"
    context = root / "context"
    context.mkdir(parents=True)
    arms = [{"id": f"phase-phone-{round(value * 100)}", "strength": value} for value in policy["strengths"]]
    rows = []
    for i, (row, item, anchors) in enumerate(corpus, 1):
        example = reference_example(engine, hift, row, item, anchors, args.root, policy)
        key = row["id"]
        baseline = args.root / "render" / f"{key}.wav"
        geometry = {"samples": len(example.stock), "vocoder_joins": emitted_joins(example.windows, len(example.stock))}
        for arm in ("stock", "zero"):
            path = context / f"{key}-{arm}.wav"
            path.hardlink_to(baseline)
            rows.append({"id": path.stem, "script": key, "arm": arm, "text": item["text"],
                         "file": path.name, "waveform_sha256": row["waveform_sha256"], **geometry})
        for arm in arms:
            # Use the existing CPU packetwise residual path. Its convolution
            # arithmetic must agree across prefix sizes before native vocoding.
            mel = replay_packetwise(model, example.mel.cpu(), arm["strength"]).to(engine.dev)
            pcm = pcm16_bytes(render_native_source(hift, mel, example.windows))
            if len(pcm) != 2 * len(example.stock) or pcm != pcm16_bytes(render_native_source(hift, mel, example.windows)):
                raise ValueError("A calibration arm changed the duration or failed to repeat exactly")
            path = context / f"{key}-{arm['id']}.wav"
            _wav(path, pcm)
            rows.append({"id": path.stem, "script": key, "arm": arm["id"], "text": item["text"],
                         "file": path.name, "waveform_sha256": digest(path), **geometry})
        print(f"validation {i}/{len(corpus)} {key}", flush=True)
    write_json(context / "summary.json", {"scope": "Causal phase residual under native-excitation calibration",
               "split": "calibration", "panel_sha256": target["panel_sha256"], "target_sha256": args.target_sha256,
               "fit_sha256": digest(args.out / "fit.json"), "hift_excitation": "candidate",
               "residual_device": "cpu-fp32", "residual_arms": arms, "rows": rows})


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    paired = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    original, target = records(args.root, args.target_sha256, ("optimize",))
    calibration, _ = records(args.root, args.target_sha256, ("calibration",))
    if (paired["target_sha256"] != args.target_sha256 or not calibration
            or {item["text"].casefold() for _, item, _ in original} & {item["text"].casefold() for _, item, _ in calibration}):
        raise ValueError("Keep paired optimizer sources and separate calibration texts")
    teacher_receipt = read_pinned(args.phones, args.phones_sha256)
    if teacher_receipt.get("repository") != "OpenPronounce/wav2vec2-base-phones-en":
        raise ValueError("Use the pinned independent acoustic phone recognizer")
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    corpus = None if args.resume_calibration else fitting_corpus(args, original, identity)
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    prepare_native_source(core.hift)
    if args.resume_calibration:
        prior = read_pinned(args.out / "fit.json", args.resume_calibration)
        expected = {"policy_sha256": args.policy_sha256, "origin_sha256": args.origin_sha256,
                    "target_sha256": args.target_sha256, "phones_sha256": args.phones_sha256}
        if any(prior.get(key) != value for key, value in expected.items()):
            raise ValueError("Calibration must use the sealed, unchanged trained weights and data")
        if args.fitting_inventory is not None and prior.get("fitting_inventory_sha256") != args.fitting_inventory_sha256:
            raise ValueError("Calibration fitting inventory must match the sealed checkpoint")
        model = load_residual(verified_file(args.out, "phase-phone.safetensors", prior["model_sha256"]))
        if args.calibration_strength is not None:
            policy = {**policy, "strengths": [args.calibration_strength]}
        calibrate(args, model, engine, core.hift, calibration, target, policy)
        return
    phones = phone_teacher(args.phones, teacher_receipt).to(engine.dev)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    teachers = seed_examples(args.root, args.origin, paired, original, policy)
    if args.seed_summary:
        seed = read_pinned(args.seed_summary, args.seed_summary_sha256)
        if (seed["target_sha256"] != args.target_sha256 or seed["origin_sha256"] != args.origin_sha256
                or not seed["summary"]["teacher_transfer"]):
            raise ValueError("Use a balanced seed with verified teacher transfer and matching primary recordings")
        if (seed.get("fitting_inventory_sha256") is not None
                and seed["fitting_inventory_sha256"] != args.fitting_inventory_sha256):
            raise ValueError("The expanded seed must use the same verified fitting inventory as waveform training")
        path = verified_file(args.seed_summary.parent, "balanced-seed.safetensors", seed["summary"]["seed_sha256"])
        model = load_residual(path).to(engine.dev).train()
    else:
        model = fit(teachers, policy, policy["seed_word_weight"], "paired-origin seed").to(engine.dev)
    teacher_info = {(args.root.resolve(), teacher.info["id"]): teacher.info for teacher in teachers}
    groups = loss_inputs(engine, core.hift, phones, corpus, teacher_info, policy)
    rows = [take.example.evidence for group in groups.values() for take in group]
    write_json(args.out / "training-evidence.json", {"rows": rows, "calibration_count": len(calibration)})
    steps, join_proof, timing_proof, blank_proof, counts = fit_waveform(model, engine, core.hift, phones, groups, policy, args.out)
    path = args.out / "phase-phone.safetensors"
    save_file({key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}, path)
    write_json(args.out / "fit.json", {"scope": "Causal E2 phase consistency with original-waveform phones",
               "policy_sha256": args.policy_sha256, "origin_sha256": args.origin_sha256,
               "seed_summary_sha256": args.seed_summary_sha256,
               "target_sha256": args.target_sha256, "phones_sha256": args.phones_sha256,
               "model_sha256": digest(path), "training_evidence_sha256": digest(args.out / "training-evidence.json"),
               "fitting_inventory_sha256": args.fitting_inventory_sha256,
               "phone_gradient_sha256": digest(args.out / "phone-gradient.json"),
               "join_gradient_sha256": digest(join_proof) if join_proof else None,
               "timing_gradient_sha256": digest(timing_proof) if timing_proof else None,
               "blank_gradient_sha256": digest(blank_proof) if blank_proof else None,
               "gain_updates": {str(gain): count for gain, count in counts.items()}, "updates": steps})
    del phones, groups
    calibrate(args, model.eval().cpu(), engine, core.hift, calibration, target, policy)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "phones", "policy", "model", "audit", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("target-sha256", "origin-sha256", "phones-sha256", "policy-sha256", "gpu"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--resume-calibration", help="SHA-256 of the sealed fit receipt to calibrate again")
    parser.add_argument("--calibration-strength", type=float, help="One gain to replay with the sealed fit")
    parser.add_argument("--seed-summary", type=Path)
    parser.add_argument("--seed-summary-sha256")
    parser.add_argument("--fitting-inventory", type=Path)
    parser.add_argument("--fitting-inventory-sha256")
    args = parser.parse_args()
    if bool(args.seed_summary) != bool(args.seed_summary_sha256):
        parser.error("Provide --seed-summary and its pinned SHA-256 together")
    if bool(args.fitting_inventory) != bool(args.fitting_inventory_sha256):
        parser.error("Provide --fitting-inventory and its pinned SHA-256 together")
    if args.calibration_strength is not None and (not args.resume_calibration
            or not isfinite(args.calibration_strength) or not 0. < args.calibration_strength <= 1.):
        parser.error("Provide a calibration gain in (0, 1] with --resume-calibration")
    run(args)
