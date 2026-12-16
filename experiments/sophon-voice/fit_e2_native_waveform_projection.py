"""Fit native E2 projection weights through continuous HiFT and timed words."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from random import Random

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock
from capture_native_word_mels import load_audited_engine
from e2_content import SpeechContent, distance
from e2_projection import PACKET_FRAMES, ProjectionCorrection
from fit_e2_packet_waveform import Example, make_example, records, waveform_objective
from fit_paired_whisper_mel import verified_file
from native_e2_packet_envelope import PacketEnvelopeTarget, origin_tables, signed_envelope_cost, target_for_take
from native_emitted_join_loss import JoinGuard, emitted_join_cost, prepare_join_guard
from native_hift_replay import pcm16_bytes, render_with_excitation
from native_hift_source import (
    excitation_terms,
    prepare_native_source,
    protected_pitch_error,
    protected_pitch_weights,
    render_native_source,
)
from native_phone_supervision import (
    PhoneTimingTargets,
    cue_blank_mask,
    extra_phone_cost,
    phone_teacher,
    phone_timing_cost,
    phone_timing_targets,
    posterior,
    retention_kl,
    word_phone_mask,
)
from render_e2_packet_lookahead import projected_features
from score_e2_packet_lookahead import SAMPLE_RATE, bounds, cue_bounds
from training_suite.training.sophon_voice.data import transcript_digest


def native_mels(engine, core, language, features, *, gradient):
    """Differentiate the current E2 solve with the actual prior state held by value."""
    import e2v2_kvc as kvc
    import e2v2_stream as original

    original._PS.clear()
    kvc._PKV.clear()
    with torch.no_grad():
        stream = engine.Render(core, language).v2
    if stream.ch != PACKET_FRAMES or stream.nt != 2 or stream.cfg != 0:
        raise ValueError("Expected the original 16-frame, two-step E2 route")
    if getattr(stream.est.proj_out, "edge_frames", 0) and stream.P <= PACKET_FRAMES:
        raise ValueError("Separate the conditioning prompt from the position-conditioned query geometry")
    output = []
    for block in features.split(stream.ch, dim=-1):
        state = kvc.start(stream, block)
        for step in range(stream.nt):
            signal, mu, cond, spk, cache, count = kvc.inputs(stream, state, step)
            time = stream.ts[step:step + 1]
            frames = state["L"]

            def velocity(x, condition, mask, speaker, prior, time=time, frames=frames, count=count):
                return kvc.est_new(stream.est, x, condition, mask, speaker, time, frames, prior, count)

            inputs = signal, mu, cond, spk, cache
            move, keys = checkpoint(velocity, *inputs, use_reentrant=False) if gradient else velocity(*inputs)
            delta_time = stream.ts[step + 1] - stream.ts[step]
            state["x"] = state["x"] + delta_time * move
            state["states"].append(state["x"])
            state["states"].kv.append(keys.detach())
        # Keep the actual updated history for the next block and bound its backward graph.
        state["states"][:] = [value.detach() for value in state["states"]]
        output.append(kvc.finish(stream, state))
    return torch.cat(output, dim=-1)


def word_intervals(anchors, size, margin):
    result = []
    for word in anchors.values():
        a, b = (bounds(word, clock) for clock in ("ctc", "whisper"))
        left = max(0, round((min(a[0], b[0]) - margin) * SAMPLE_RATE))
        right = min(size, round((max(a[1], b[1]) + margin) * SAMPLE_RATE))
        if left < right:
            result.append((left, right))
    return result


def first_word_context(anchors, samples, before, after):
    """Use the independently supported first word's CTC clock for the cue-to-word region."""
    anchor = anchors.get(0)
    if anchor is None:
        return None
    onset, end = bounds(anchor, "ctc")
    left = max(0, round((onset - before) * SAMPLE_RATE))
    right = min(samples, round((end + after) * SAMPLE_RATE))
    return (left, right) if right > left else None


def word_error(audio, stock, intervals, peaks):
    if not intervals.numel():
        return audio.sum() * 0
    def region_sum(values):
        cumulative = F.pad(values.cumsum(dim=0), (1, 0))
        return (cumulative[intervals[:, 1]] - cumulative[intervals[:, 0]]).clamp_min(0)
    ratio = region_sum((audio - stock).square()) / region_sum(stock.square()).clamp_min(1e-6)
    errors = (ratio + 1e-8).sqrt() - 1e-4
    return errors.topk(min(peaks, len(intervals))).values.mean()


@dataclass
class OnsetGuard:
    frames: torch.Tensor
    window: torch.Tensor
    bands: torch.Tensor
    reference_levels: torch.Tensor


def onset_levels(audio, window, bands):
    bins = torch.stft(audio, n_fft=len(window), hop_length=SAMPLE_RATE // 200, window=window,
                      return_complex=True, pad_mode="constant")
    power = bins.real.square() + bins.imag.square()
    return (bands @ power + 1e-6).log10()


def prepare_onset_guard(audio, anchors):
    window = torch.hann_window(SAMPLE_RATE // 50, device=audio.device, dtype=audio.dtype)
    centers = torch.fft.rfftfreq(len(window), 1 / SAMPLE_RATE, device=audio.device)
    edges = torch.tensor([80, 500, 1500, 3500, 8000], device=audio.device)
    bands = ((centers >= edges[:-1, None]) & (centers < edges[1:, None])).to(audio.dtype)
    bands = bands / (len(window) * window.square().sum())
    reference = onset_levels(audio, window, bands)
    times = torch.arange(reference.shape[-1], device=audio.device) / 200
    frames = onset_frames(times, anchors)
    return OnsetGuard(frames, window, bands, reference) if frames.any() else None


def onset_frames(times, anchors):
    frames = torch.zeros_like(times, dtype=torch.bool)
    for word in anchors.values():
        a, b = (bounds(word, clock)[0] for clock in ("ctc", "whisper"))
        frames |= (times >= min(a, b) - .025) & (times <= max(a, b) + .055)
    return frames


def optimizer_epoch(groups, random):
    """Visit every fitting take once, alternating available cue groups."""
    columns = [random.sample(groups[group], len(groups[group])) for group in sorted(groups)]
    return [take for row in zip_longest(*columns) for take in row if take is not None]


def load_content(args, device):
    if args.content_encoder is None or not args.content_plan_sha256:
        raise ValueError("Pin the encoder snapshot and content plan")
    plan = read_pinned(args.content_plan, args.content_plan_sha256)
    files = {"config.json", "model.safetensors", "preprocessor_config.json"}
    if (plan["model"] != "facebook/w2v-bert-2.0" or plan["revision"] != args.content_encoder.name
            or plan["layers"] != [8, 16] or not 0 < plan["weight"] <= 10
            or set(plan["files"]) != files
            or any(digest(args.content_encoder / name) != plan["files"][name] for name in files)):
        raise ValueError("Use the pinned frozen speech encoder and frontend")
    return SpeechContent(args.content_encoder, plan, device)


def onset_error(audio, guard):
    difference = onset_levels(audio, guard.window, guard.bands) - guard.reference_levels
    selected = difference[:, guard.frames]
    # A magnitude envelope preserves evidence for word timing without requiring
    # the learned source to reproduce the stock carrier phase sample for sample.
    change = torch.diff(difference, dim=-1, prepend=difference[:, :1])[:, guard.frames]
    return F.smooth_l1_loss(selected, torch.zeros_like(selected), beta=.25) + (
        F.smooth_l1_loss(change, torch.zeros_like(change), beta=.25)
    )


@dataclass
class PitchGuard:
    windows: list[tuple[torch.Tensor, torch.Tensor]]
    samples: int


@dataclass
class GuardedTake:
    example: Example
    conditioning: torch.Tensor
    eager_stock: torch.Tensor
    intervals: torch.Tensor
    language: str
    onset: OnsetGuard | None
    content: tuple[torch.Tensor, torch.Tensor] | None = None
    protected_source: torch.Tensor | None = None
    pitch: PitchGuard | None = None
    phones: tuple[torch.Tensor, torch.Tensor] | None = None
    phone_timing: PhoneTimingTargets | None = None
    cue_blanks: tuple[torch.Tensor, torch.Tensor] | None = None
    signed_envelope: PacketEnvelopeTarget | None = None
    joins: JoinGuard | None = None
    first_context: torch.Tensor | None = None


@torch.no_grad()
def prepare_take(engine, core, source, row, native, item, anchors, policy):
    original = source / "render" / f'{row["id"]}.wav'
    if (native["waveform_sha256"] != row["waveform_sha256"]
            or digest(original.with_suffix(".safetensors")) != native["latent_sha256"]):
        raise ValueError("The guarded decoder target must bind the exact original Talker frames")
    conditioning = projected_features(engine, core, original, native)
    example = make_example(engine, core.hift, row, item, anchors, source, policy)
    spans = word_intervals(anchors, len(example.stock), policy["word_margin_s"])
    intervals = torch.tensor(spans, dtype=torch.long, device=engine.dev).reshape(-1, 2)
    protected = None
    pitch_guard = None
    if spans and (policy.get("source_weight") or policy.get("pitch_weight")):
        protected = torch.zeros_like(example.stock, dtype=torch.bool)
        for start, stop in spans:
            protected[start:stop] = True
    pitch_mask = protected
    if policy.get("pitch_weight") and policy.get("pitch_scope") == "utterance":
        pitch_mask = torch.ones_like(example.stock, dtype=torch.bool)
    pitch_windows = []

    def record_pitch(window, pitch):
        pitch_windows.append((pitch.detach(), protected_pitch_weights(window, pitch_mask)))

    if policy.get("hift_excitation") == "candidate":
        observe_pitch = record_pitch if pitch_mask is not None and policy.get("pitch_weight") else None
        reconstructed = render_native_source(core.hift, example.mel, example.windows, observe_pitch=observe_pitch)
        if pcm16_bytes(reconstructed) != pcm16_bytes(example.stock):
            raise ValueError("Native-source training must reproduce the exact stock PCM for every take")
        if pitch_windows:
            count = int(torch.stack([weights.sum() for _, weights in pitch_windows]).sum())
            if count != int(pitch_mask.sum()) or not count:
                raise ValueError("Pitch supervision must cover every protected sample exactly once")
            pitch_guard = PitchGuard(pitch_windows, count)
            example.evidence["protected_pitch_samples"] = count
    baseline = native_mels(engine, core, native["language"], conditioning, gradient=False)
    if tuple(baseline.shape) != tuple(example.mel.shape):
        raise ValueError("The differentiable E2 path must use the exact original frame count")
    protected_source = protected if policy.get("source_weight") else None
    if protected_source is not None:
        example.evidence["protected_source_samples"] = int(protected_source.sum())
    onset = prepare_onset_guard(example.stock, anchors) if policy.get("onset_weight", 0.) else None
    example.evidence["complete_word_guards"] = len(intervals)
    example.evidence["eager_stock_mel_difference"] = float((baseline - example.mel).abs().mean())
    if onset is not None:
        example.evidence["protected_onset_spectral_frames"] = int(onset.frames.sum())
    joins = None
    if policy.get("emitted_join_weight", 0.):
        joins = prepare_join_guard(example.stock, example.windows, fixed_reference=True)
        if joins is not None:
            example.evidence["protected_emitted_joins"] = len(joins.centers)
    first_context = None
    if policy.get("first_word_context_weight", 0.):
        span = first_word_context(anchors, len(example.stock), policy["first_word_context_s"],
                                  policy["word_margin_s"])
        if span is not None:
            first_context = torch.tensor([span], device=engine.dev)
            example.evidence["first_context_samples"] = span[1] - span[0]
    return GuardedTake(example, conditioning, baseline, intervals, native["language"], onset,
                       protected_source=protected_source, pitch=pitch_guard, joins=joins,
                       first_context=first_context)


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    excitation = policy.get("hift_excitation", "exact-stock")
    if excitation not in ("exact-stock", "candidate"):
        raise ValueError("Choose an explicit original HiFT excitation path")
    source_weight = policy.get("source_weight", 0.)
    if not 0 <= source_weight <= 10 or (source_weight and excitation != "candidate"):
        raise ValueError("A bounded source loss requires differentiable native excitation")
    pitch_weight = policy.get("pitch_weight", 0.)
    if not 0 <= pitch_weight <= 10 or (pitch_weight and excitation != "candidate"):
        raise ValueError("A bounded pitch loss requires differentiable native excitation")
    pitch_scope = policy.get("pitch_scope", "words")
    if pitch_scope not in ("words", "utterance") or (pitch_scope == "utterance" and not pitch_weight):
        raise ValueError("Choose word or whole-utterance supervision with an active native pitch loss")
    phone_weight = policy.get("phone_weight", 0.)
    if not 0 <= phone_weight <= 10:
        raise ValueError("Use a bounded phone loss with the original differentiable vocoder")
    if bool(phone_weight) != bool(args.phone_manifest and args.phone_manifest_sha256):
        raise ValueError("Phone supervision requires an independent pinned phone teacher")
    phone_timing_weight = policy.get("phone_timing_weight", 0.)
    if not 0 <= phone_timing_weight <= 10 or (phone_timing_weight and not phone_weight):
        raise ValueError("Phone timing requires bounded supervision and a pinned phone teacher")
    cue_blank_weight = policy.get("cue_blank_weight", 0.)
    phone_tail_fraction = policy.get("phone_tail_fraction", .1)
    if not 0 <= cue_blank_weight <= 10 or (
            cue_blank_weight and (not phone_weight or not 0 < phone_tail_fraction <= 1)):
        raise ValueError("Cue blank supervision requires bounded phone losses and a pinned phone teacher")
    envelope_weight = policy.get("signed_envelope_weight", 0.)
    if not 0 <= envelope_weight <= 10 or bool(envelope_weight) != bool(args.origin_plan and args.origin_plan_sha256):
        raise ValueError("Use a bounded signed-envelope loss with a pinned paired-origin plan")
    join_weight = policy.get("emitted_join_weight", 0.)
    if not 0 <= join_weight <= 10:
        raise ValueError("Use a bounded emitted-join loss against the original PCM")
    first_context_weight = policy.get("first_word_context_weight", 0.)
    if not 0 <= first_context_weight <= 10 or (
            first_context_weight and not 0 < policy.get("first_word_context_s", 0.) <= .5):
        raise ValueError("Use a bounded first-word context loss and pre-onset window")
    previous = read_pinned(args.previous / "fit/fit.json", args.previous_fit_sha256)
    seed = read_pinned(args.seed_fit / "fit.json", args.seed_fit_sha256)
    selection = read_pinned(args.seed_selection, args.seed_selection_sha256)
    calibration_run = read_pinned(args.seed_calibration, selection["render_sha256"])
    if (not selection["eligible"] or calibration_run["fit_sha256"] != args.seed_fit_sha256
            or calibration_run["hift_excitation"] != "exact-stock"):
        raise ValueError("Warm start requires the passed development projection under stock excitation")
    arm, = [row for row in calibration_run["residual_arms"] if row["id"] == selection["candidate"]]
    archive, older = records(args.previous, previous["target_sha256"], ("optimize",))
    development, target = records(args.root, args.target_sha256, ("optimize", "calibration"))
    active = [row for row in development if row[1]["partition"] == "optimize"]
    calibration = [row[0]["id"] for row in development if row[1]["partition"] == "calibration"]
    cohorts = [(args.previous, archive, older), (args.root, active, target)]
    all_rows = archive + development
    if args.additional_root is not None:
        expanded, expansion = records(args.additional_root, args.additional_target_sha256, ("optimize", "calibration"))
        cohorts.append((args.additional_root, [row for row in expanded if row[1]["partition"] == "optimize"], expansion))
        all_rows += expanded
    unique = {transcript_digest(row[1]["text"]) for row in all_rows}
    if len(unique) != len(all_rows) or not calibration:
        raise ValueError("Keep development roles and transcripts disjoint")
    origins = origin_tables(args.origin_plan, args.origin_plan_sha256, {
        root.resolve(): digest(root / "context/summary.json") for root, _, _ in cohorts
    }) if envelope_weight else {}
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    for root, _, observation in cohorts:
        source_identity = read_pinned(root / "render/source.json", observation["source_sha256"])
        if any(identity[key] != source_identity[key] for key in ("voice_sha256", "audit_sha256", "upstream_commit")):
            raise ValueError("Use the same original decoder and conditioning voice throughout the fit")
    engine, core = load_audited_engine(args, identity)
    core.dec.eval().requires_grad_(False)
    core.hift.eval().requires_grad_(False)
    render = render_with_excitation
    if excitation == "candidate":
        prepare_native_source(core.hift)
        render = render_native_source
    content = load_content(args, engine.dev) if args.content_plan is not None else None
    phones = None
    if phone_weight:
        phone_manifest = read_pinned(args.phone_manifest, args.phone_manifest_sha256)
        if phone_manifest["repository"] != "OpenPronounce/wav2vec2-base-phones-en":
            raise ValueError("Use the independent acoustic phone teacher for waveform supervision")
        phones = phone_teacher(args.phone_manifest, phone_manifest).to(engine.dev)
        phone_stride, phone_field = convolution_clock(phones.config.conv_kernel, phones.config.conv_stride)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    groups = defaultdict(list)
    sources = [(root, item) for root, rows, _ in cohorts for item in rows]
    captures = {
        root: {row["id"]: row for row in read_pinned(root / "render/summary.json", observation["capture_sha256"])["rows"]}
        for root, _, observation in cohorts
    }
    for index, (root, (row, item, anchors)) in enumerate(sources, 1):
        take = prepare_take(engine, core, root, row, captures[root][row["id"]], item, anchors, policy)
        if origins:
            take.signed_envelope = target_for_take(origins[root.resolve()], row, item, anchors, engine.dev,
                                                   policy["min_stock_pulse_db"])
            take.example.evidence["signed_envelope_frames"] = (len(take.signed_envelope.frames)
                                                               if take.signed_envelope is not None else 0)
        if content is not None and anchors:
            pcm = take.example.stock[None]
            with torch.no_grad():
                if index == 1:
                    take.example.evidence["content_frontend_max_error"] = content.check_frontend(pcm)
                reference = content.features(pcm)
            # The 20 ms pairs each center between two 25 ms filters.
            times = torch.arange(reference.shape[-2], device=engine.dev) * .02 + .0175
            frames = onset_frames(times, anchors)
            take.example.evidence["content_onset_frames"] = int(frames.sum())
            if frames.any():
                take.content = frames, reference[..., frames, :].contiguous()
        if phones is not None and len(take.intervals):
            with torch.no_grad():
                reference = posterior(phones, take.example.stock)
                frames = word_phone_mask(len(reference), take.intervals, phone_stride, phone_field)
                if frames.any():
                    take.phones = frames, reference[frames]
                take.example.evidence["protected_phone_frames"] = int(frames.sum())
                blank = phones.config.pad_token_id
                if phone_timing_weight:
                    take.phone_timing = phone_timing_targets(reference, anchors, phone_stride, phone_field, blank)
                    if take.phone_timing is not None:
                        take.example.evidence["phone_timing_words"] = take.phone_timing.words
                if cue_blank_weight:
                    window = cue_bounds(item, anchors, len(take.example.stock) / SAMPLE_RATE)
                    if window is not None:
                        cue_frames = cue_blank_mask(reference, window, take.intervals, phone_stride, phone_field, blank)
                        if cue_frames.any():
                            take.cue_blanks = cue_frames, reference
                            take.example.evidence["protected_cue_blank_frames"] = int(cue_frames.sum())
        label = item["cue"] if take.example.projector is not None else "preserve"
        groups[label].append(take)
        print(f"prepared {index}/{len(sources)}", flush=True)
    if len(groups.keys() - {"preserve"}) < policy["min_cue_types"]:
        raise ValueError("Too few independently bounded cue classes for native waveform training")
    write_json(args.out / "anchor-audit.json", {
        "archived_optimize_count": len(archive), "fresh_optimize_count": len(active),
        "calibration_count": len(calibration),
        "additional_optimize_count": len(sources) - len(archive) - len(active),
        "groups": {label: [take.example.evidence for take in takes] for label, takes in groups.items()},
    })

    original = core.dec.estimator.proj_out
    seed_model = seed["model"]
    initial = load_file(verified_file(args.seed_fit, seed_model["file"], seed_model["sha256"]), device=engine.dev)
    edge_frames = policy.get("edge_frames", 0)
    trained = ProjectionCorrection(original, initial, arm["strength"], edge_frames=edge_frames)
    core.dec.estimator.proj_out = trained
    projection_parameters = {name: value for name, value in trained.named_parameters() if value.requires_grad}
    parameters = tuple(projection_parameters.values())
    starting = tuple(value.detach().clone() for value in parameters)
    optimizer = torch.optim.AdamW(parameters, lr=policy["lr"])
    random = Random(policy["seed"])
    classes = sorted(groups)
    remaining = []
    cycle = []
    pitch_gradient_pin = None
    phone_gradient_pin = None
    phone_timing_gradient_pin = None
    cue_blank_gradient_pin = None
    envelope_gradient_pin = None
    join_gradient_pin = None
    first_context_gradient_pin = None
    voiced_threshold = float(core.hift.m_source.l_sin_gen.voiced_threshold) if pitch_weight else None
    for step in range(1, policy["updates"] + 1):
        if policy.get("cover_optimizer"):
            if not remaining:
                remaining = list(reversed(optimizer_epoch(groups, random)))
            take = remaining.pop()
        else:
            label = classes[(step - 1) % len(classes)]
            take = random.choice(groups[label])
        optimizer.zero_grad(set_to_none=True)
        eager = native_mels(engine, core, take.language, take.conditioning, gradient=True)
        # Exact at zero. Remove the fixed eager-vs-scheduled control discrepancy
        # while retaining the waveform effect and gradient of the new weights.
        mel = take.example.mel + (eager - take.eager_stock)
        source_error = None
        pitch_error = None
        observations = {}
        if take.protected_source is not None:
            measured = []

            def compare_source(window, actual):
                measured.extend(excitation_terms(window, actual, take.protected_source))

            observations["observe_excitation"] = compare_source
        if take.pitch is not None:
            reference = iter(take.pitch.windows)
            pitch_terms = []

            def compare_pitch(_, actual):
                original, weights = next(reference)
                pitch_terms.append(protected_pitch_error(actual, original, weights, voiced_threshold))

            observations["observe_pitch"] = compare_pitch
        audio = render(core.hift, mel, take.example.windows, recompute=True, **observations)
        if take.protected_source is not None:
            errors, energies = zip(*measured, strict=True)
            source_error = torch.stack(errors).sum() / torch.stack(energies).sum().clamp_min(1e-5)
        if take.pitch is not None:
            if next(reference, None) is not None:
                raise ValueError("Training pitch did not cover all original decoder windows")
            pitch_error = torch.stack(pitch_terms).sum() / take.pitch.samples
            if pitch_gradient_pin is None and float(pitch_error.detach()) > 0:
                gradient = torch.autograd.grad(pitch_error, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradient if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("Protected pitch must yield a finite native projection gradient")
                evidence = args.out / "pitch-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step,
                                      "pitch_error": float(pitch_error.detach()), "gradient_norm": norm,
                                      "protected_samples": take.pitch.samples})
                pitch_gradient_pin = digest(evidence)
                del gradient
        loss, error, pulse = waveform_objective(audio, take.example, policy)
        worst_words = word_error(audio, take.example.stock, take.intervals, policy["worst_words"])
        trust = sum((value - seed_value).square().mean() for value, seed_value in zip(parameters, starting, strict=True))
        loss = loss + policy["word_wave_weight"] * worst_words + policy["seed_weight"] * trust
        first_context_loss = None
        if take.first_context is not None:
            first_context_loss = word_error(audio, take.example.stock, take.first_context, 1)
            if first_context_gradient_pin is None and float(first_context_loss.detach()) > 0:
                gradients = torch.autograd.grad(first_context_loss, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradients if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("First-word context protection must yield a finite native projection gradient")
                evidence = args.out / "first-context-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step, "gradient_norm": norm,
                                      "protected_samples": take.example.evidence["first_context_samples"]})
                first_context_gradient_pin = digest(evidence)
                del gradients
            loss = loss + first_context_weight * first_context_loss
        if source_error is not None:
            loss = loss + source_weight * source_error
        if pitch_error is not None:
            loss = loss + pitch_weight * pitch_error
        onset = None
        if take.onset is not None:
            onset = onset_error(audio, take.onset)
            loss = loss + policy["onset_weight"] * onset
        content_loss = None
        if take.content is not None:
            frames, reference = take.content
            estimate = content.features(audio[None])[..., frames, :]
            content_loss = distance(estimate, reference)
            loss = loss + content.weight * content_loss
        phone_loss = None
        cue_blank_loss = None
        if take.phones is not None or take.cue_blanks is not None or take.phone_timing is not None:
            phone_probs = posterior(phones, audio)
        if take.phones is not None:
            frames, stock_phones = take.phones
            phone_loss = retention_kl(phone_probs[frames], stock_phones)
            if phone_gradient_pin is None and float(phone_loss.detach()) > 0:
                gradient = torch.autograd.grad(phone_loss, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradient if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("Phone protection must yield a finite native projection gradient")
                evidence = args.out / "phone-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step,
                                      "phone_kl": float(phone_loss.detach()), "gradient_norm": norm,
                                      "protected_frames": len(stock_phones)})
                phone_gradient_pin = digest(evidence)
                del gradient
            loss = loss + phone_weight * phone_loss
        if take.phone_timing is not None:
            timing_loss = phone_timing_cost(phone_probs, take.phone_timing)
            if phone_timing_gradient_pin is None and float(timing_loss.detach()) > 0:
                gradients = torch.autograd.grad(timing_loss, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradients if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("Phone timing must yield a finite native projection gradient")
                evidence = args.out / "phone-timing-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step,
                                      "loss": float(timing_loss.detach()), "gradient_norm": norm,
                                      "aligned_words": take.phone_timing.words})
                phone_timing_gradient_pin = digest(evidence)
                del gradients
            loss = loss + phone_timing_weight * timing_loss
        if take.cue_blanks is not None:
            frames, stock_phones = take.cue_blanks
            cue_blank_loss = extra_phone_cost(phone_probs, stock_phones, frames, phones.config.pad_token_id,
                                              phone_tail_fraction)
            if cue_blank_gradient_pin is None and float(cue_blank_loss.detach()) > 0:
                gradients = torch.autograd.grad(cue_blank_loss, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradients if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("Cue blank protection must yield a finite native projection gradient")
                evidence = args.out / "cue-blank-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step,
                                      "gradient_norm": norm, "protected_frames": int(frames.sum())})
                cue_blank_gradient_pin = digest(evidence)
                del gradients
            loss = loss + cue_blank_weight * cue_blank_loss
        if take.signed_envelope is not None:
            signed = signed_envelope_cost(mel[0], take.example.mel[0], take.signed_envelope)
            if envelope_gradient_pin is None:
                gradients = torch.autograd.grad(signed, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradients if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("The signed envelope must yield a finite native projection gradient")
                evidence = args.out / "signed-envelope-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step, "loss": float(signed.detach()),
                                      "gradient_norm": norm, "frames": len(take.signed_envelope.frames)})
                envelope_gradient_pin = digest(evidence)
                del gradients
            loss += envelope_weight * signed
        join_loss = None
        if take.joins is not None:
            join_loss = emitted_join_cost(audio, take.joins)
            if join_gradient_pin is None and float(join_loss.detach()) > 0:
                gradients = torch.autograd.grad(join_loss, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(value.detach().square().sum()) for value in gradients if value is not None) ** .5
                if not 0 < norm < float("inf"):
                    raise ValueError("The emitted-join loss must yield a finite native projection gradient")
                evidence = args.out / "join-gradient.json"
                write_json(evidence, {"id": take.example.evidence["id"], "update": step,
                                      "gradient_norm": norm, "protected_joins": len(take.joins.centers)})
                join_gradient_pin = digest(evidence)
                del gradients
            loss = loss + join_weight * join_loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite lexical waveform objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, policy["grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        cycle.append((float(loss.detach()), float(worst_words.detach()), float(error),
                      None if pulse is None else float(pulse) - take.example.reference_pulse,
                      None if onset is None else float(onset.detach()),
                      None if content_loss is None else float(content_loss.detach()),
                      None if source_error is None else float(source_error.detach()),
                      None if pitch_error is None else float(pitch_error.detach()),
                      None if phone_loss is None else float(phone_loss.detach()),
                      None if join_loss is None else float(join_loss.detach()),
                      None if cue_blank_loss is None else float(cue_blank_loss.detach()),
                      None if first_context_loss is None else float(first_context_loss.detach())))
        if step % 5 == 0 or step == policy["updates"]:
            pulse_deltas = [row[3] for row in cycle if row[3] is not None]
            pulse_delta = sum(pulse_deltas) / len(pulse_deltas) if pulse_deltas else None
            onsets = [row[4] for row in cycle if row[4] is not None]
            mean_onset = sum(onsets) / len(onsets) if onsets else None
            content_losses = [row[5] for row in cycle if row[5] is not None]
            mean_content = sum(content_losses) / len(content_losses) if content_losses else None
            source_losses = [row[6] for row in cycle if row[6] is not None]
            mean_source = sum(source_losses) / len(source_losses) if source_losses else None
            pitch_losses = [row[7] for row in cycle if row[7] is not None]
            mean_pitch = sum(pitch_losses) / len(pitch_losses) if pitch_losses else None
            phone_losses = [row[8] for row in cycle if row[8] is not None]
            mean_phone = sum(phone_losses) / len(phone_losses) if phone_losses else None
            join_losses = [row[9] for row in cycle if row[9] is not None]
            mean_join = sum(join_losses) / len(join_losses) if join_losses else None
            cue_blank_losses = [row[10] for row in cycle if row[10] is not None]
            mean_cue_blank = sum(cue_blank_losses) / len(cue_blank_losses) if cue_blank_losses else None
            first_context_losses = [row[11] for row in cycle if row[11] is not None]
            mean_first_context = sum(first_context_losses) / len(first_context_losses) if first_context_losses else None
            peak = torch.cuda.max_memory_reserved() // (1024 * 1024)
            print(f"native update {step}/{policy['updates']} mean_loss {sum(row[0] for row in cycle)/len(cycle):.6f} "
                  f"worst_words {sum(row[1] for row in cycle)/len(cycle):.6f} "
                  f"pulse_delta_db {pulse_delta} onset_error {mean_onset} "
                  f"content_error {mean_content} "
                  f"{f'source_error {mean_source} ' if source_weight else ''}"
                  f"{f'pitch_error {mean_pitch} ' if pitch_weight else ''}"
                  f"{f'phone_kl {mean_phone} ' if phone_weight else ''}"
                  f"{f'join_loss {mean_join} ' if join_weight else ''}"
                  f"{f'cue_blank_loss {mean_cue_blank} ' if cue_blank_weight else ''}"
                  f"{f'first_context_loss {mean_first_context} ' if first_context_weight else ''}"
                  f"peak_reserved_mib {peak}", flush=True)
            cycle.clear()
    if pitch_weight and pitch_gradient_pin is None:
        raise ValueError("Pitch supervision did not record a native projection gradient")
    if phone_weight and phone_gradient_pin is None:
        raise ValueError("Phone supervision did not record a native projection gradient")
    if phone_timing_weight and phone_timing_gradient_pin is None:
        raise ValueError("Phone timing did not record a native projection gradient")
    if cue_blank_weight and cue_blank_gradient_pin is None:
        raise ValueError("Cue blank supervision did not record a native projection gradient")
    if envelope_weight and envelope_gradient_pin is None:
        raise ValueError("Signed-envelope supervision did not record a native projection gradient")
    if join_weight and join_gradient_pin is None:
        raise ValueError("Emitted-join supervision did not record a native projection gradient")
    if first_context_weight and first_context_gradient_pin is None:
        raise ValueError("First-word context supervision did not record a native projection gradient")
    out = args.out / "projection.safetensors"
    save_file({name: value.detach().cpu() for name, value in projection_parameters.items()}, out)
    write_json(args.out / "fit.json", {
        "scope": "Native two-step E2 velocity projection trained through HiFT with protected words",
        "hift_excitation": excitation,
        "policy_sha256": args.policy_sha256, "panel_sha256": target["panel_sha256"],
        "target_sha256": args.target_sha256, "anchor_audit_sha256": digest(args.out / "anchor-audit.json"),
        "previous_fit_sha256": args.previous_fit_sha256, "seed_fit_sha256": args.seed_fit_sha256,
        "seed_selection_sha256": args.seed_selection_sha256, "seed_strength": arm["strength"],
        "calibration_ids": calibration, "strengths": policy["strengths"],
        "additional_target_sha256": args.additional_target_sha256,
        "registered_transcripts": sorted(unique),
        "content_plan_sha256": args.content_plan_sha256,
        **({"source_weight": source_weight} if source_weight else {}),
        **({"pitch_weight": pitch_weight, "pitch_scope": pitch_scope,
            "pitch_gradient_sha256": pitch_gradient_pin} if pitch_weight else {}),
        **({"phone_weight": phone_weight, "phone_manifest_sha256": args.phone_manifest_sha256,
            "phone_gradient_sha256": phone_gradient_pin} if phone_weight else {}),
        **({"phone_timing_weight": phone_timing_weight,
            "phone_timing_gradient_sha256": phone_timing_gradient_pin} if phone_timing_weight else {}),
        **({"cue_blank_weight": cue_blank_weight, "phone_tail_fraction": phone_tail_fraction,
            "cue_blank_gradient_sha256": cue_blank_gradient_pin} if cue_blank_weight else {}),
        **({"signed_envelope_weight": envelope_weight, "origin_plan_sha256": args.origin_plan_sha256,
            "signed_envelope_gradient_sha256": envelope_gradient_pin} if envelope_weight else {}),
        **({"emitted_join_weight": join_weight, "join_gradient_sha256": join_gradient_pin} if join_weight else {}),
        **({"first_word_context_weight": first_context_weight, "first_word_context_s": policy["first_word_context_s"],
            "first_context_gradient_sha256": first_context_gradient_pin} if first_context_weight else {}),
        "model": {"file": out.name, "sha256": digest(out), "mel_bands": len(trained.bias_delta),
                  "edge_frames": edge_frames},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "previous", "seed-fit", "seed-selection", "seed-calibration", "policy",
                 "out", "model", "audit", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("policy-sha256", "target-sha256", "previous-fit-sha256", "seed-fit-sha256",
                 "seed-selection-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    for name in ("additional-root", "content-plan", "content-encoder", "phone-manifest", "origin-plan"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--additional-target-sha256")
    parser.add_argument("--content-plan-sha256")
    parser.add_argument("--phone-manifest-sha256")
    parser.add_argument("--origin-plan-sha256")
    args = parser.parse_args()
    if bool(args.origin_plan) != bool(args.origin_plan_sha256):
        parser.error("Provide the origin plan and its SHA-256 together")
    run(args)
