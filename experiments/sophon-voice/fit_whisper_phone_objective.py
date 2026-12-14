"""Train one shared native spectral update against the phonetic loss at both strengths."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Callable
import wave

import numpy as np
from sklearn.model_selection import GroupKFold
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from compare_native_vocoder_energy import load_model, vocode
from fit_native_whisper_spectrum import (
    OpeningContrast, OpeningSpectrum, SpectralStreamState, WhisperVoicingGuard, adapter_change, add_spectral_change,
    apply_adapter, frame_context, input_file,
)
from native_delivery_pitch import load_engine
from probe_whisper_phone_retention import common_descent, phone_teacher, phonetic_loss
from whisper_lexical_targets import register_lexical_targets


RADII = (0.01, 0.02, 0.04)
MAX_NORM_SHIFT = 0.02


@dataclass
class Example:
    identity: str
    actor: str
    script: str
    residual_norm: float
    losses: Callable[[torch.Tensor], torch.Tensor]
    residual: Callable[[torch.Tensor], torch.Tensor]
    baseline: torch.Tensor
    gradient: torch.Tensor | None
    norm_gradient: torch.Tensor | None


def band_basis(bands=80, controls=6):
    locations = np.linspace(0, controls - 1, bands)
    return torch.from_numpy(np.maximum(0, 1 - np.abs(locations[:, None] - np.arange(controls))))


def spectral_update(original, weights, plan, guard, basis, smoothing):
    """Use the same causal support and spectral bound as scheduled native replay."""
    smoothed = smooth_spectral_weights(weights, plan["smoothing_mel_bins"])
    guarded = apply_adapter(original, smoothed, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                            causal_floor=plan["activity_floor_log_mel"], state=SpectralStreamState(), guard=guard)
    baseline = guarded - original
    support = baseline.ne(0).any(dim=0)
    features = frame_context(np.ascontiguousarray(original.T.numpy()))
    raw = torch.from_numpy(np.einsum("fi,bi->bf", features, weights["coef"], dtype=np.float64) + weights["bias"][:, None])
    cap = plan["max_log_mel_delta"]

    def residual(parameters):
        gains = 1 + basis @ parameters
        changed = smoothing @ (raw * gains[:, None])
        changed = changed - changed.mean(dim=0, keepdim=True)
        changed = changed * (cap / changed.abs().amax(dim=0, keepdim=True).clamp_min(cap))
        return (changed * support).to(original.dtype)

    start = residual(torch.zeros(basis.shape[1], dtype=basis.dtype))
    torch.testing.assert_close(start, baseline, atol=1e-6, rtol=1e-5)
    if not start.norm() > 0:
        raise ValueError("The native training case has no active whisper correction")
    return residual


def scaled_weights(weights, gains):
    return {"coef": weights["coef"] * gains[:, None], "bias": weights["bias"] * gains}


def opening_update(original, weights, plan, guard, basis, frames):
    smoothing = plan["smoothing_mel_bins"]
    parent = smooth_spectral_weights(weights, smoothing)

    def residual(parameters):
        opening = None
        if parameters.ne(0).any():
            if basis is None:
                opening = OpeningContrast(frames, tuple(parameters.tolist()))
            else:
                updated = scaled_weights(weights, (1 + basis @ parameters).numpy())
                opening = OpeningSpectrum(frames, smooth_spectral_weights(updated, smoothing))
        return adapter_change(original, parent, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                              causal_floor=plan["activity_floor_log_mel"], state=SpectralStreamState(), guard=guard,
                              opening=opening)

    return residual


def original_packet_renderer(args, mels):
    clock = read_pinned(args.window_clock, args.window_clock_sha256)
    if (clock["original_mels_sha256"] != mels["sha256"] or not clock["all_original_mels_and_pcm_exact"]
            or len(clock["rows"]) != clock["cases"]):
        raise ValueError("The recorded HiFT window clock does not match the original training mels")
    stock_meta = read_pinned(args.stock / "summary.json", input_file(mels)["stock_sha256"])
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    if (stock_meta["completed"] != stock_meta["replay_exact"]
            or {row["id"] for row in stock_meta["rows"]} != {row["id"] for row in clock["rows"]}):
        raise ValueError("The saved window clock does not cover all original stock replays")
    torch.manual_seed(source["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    by_id = {row["id"]: row["vocoder_batches"] for row in clock["rows"]}
    write_json(args.ready_file, {"gpu_uuid": args.gpu, "window_clock_sha256": args.window_clock_sha256})

    def setup(entry, mel):
        batches = by_id[entry["id"]]

        @torch.inference_mode()
        def render(value):
            state = SimpleNamespace(mel_cum=None, off=0)
            mel_device = value.to("cuda").unsqueeze(0)
            parts = []
            for batch in batches:
                prefix = batch[0]["prefix_frames"]
                if any(window["prefix_frames"] != prefix for window in batch):
                    raise ValueError("A native batched vocoder call must share the observed mel prefix")
                state.mel_cum = mel_device[:, :, :prefix]
                windows = [(state, item["start_frame"], item["final"]) for item in batch]
                for waveform, (_, start, _) in zip(engine.EN._hift_batch(core.hift, windows), windows, strict=True):
                    parts.append(engine.Render.after_wav(state, waveform, start))
            pcm = (np.clip(np.concatenate(parts), -1, 1) * 32767).astype("<i2")
            if len(pcm) != entry["pcm_samples"]:
                raise ValueError("The native vocoder window schedule changed the playback sample clock")
            return torch.from_numpy(pcm.astype(np.float32) / 32768)

        reference = args.stock / f"{entry['id']}.wav"
        if digest(reference) != entry["waveform_sha256"]:
            raise ValueError("The original training waveform digest changed")
        with wave.open(str(reference), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
                raise ValueError("Use the original native 24 kHz PCM waveform")
            stock = torch.from_numpy(np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768)
        torch.testing.assert_close(render(mel), stock, rtol=0, atol=0)
        return render, stock

    return setup


def collect_examples(args, plan, spectral, weights, basis, lexical_targets, opening_frames=None, *, guard_training_mels=None):
    audit, mels, admission, guard = (input_file(plan[key]) for key in ("audit", "mels", "admission", "guard"))
    training = read_pinned(args.training_plan, args.training_plan_sha256)
    guard_banks = {bank["mels_sha256"] for bank in guard.get("conditioning_voices", {}).values()}
    guard_banks.add(guard.get("mels_sha256"))
    if guard_training_mels is not None:
        input_file(guard_training_mels)
    guard_origin = plan["mels"] if guard_training_mels is None else guard_training_mels
    if (mels["registration_sha256"] != args.training_plan_sha256 or guard_origin["sha256"] not in guard_banks
            or mels["mel_hop_samples"] != 480 or mels["sample_rate_hz"] != 24000):
        raise ValueError("Use the original registered native training sample clock")
    by_id = {row["id"]: row for row in mels["rows"]}
    scripts = {row["id"]: row["text_sha256"] for row in training["pairs"]}
    eligible = [row for row in admission["rows"] if row["admitted"]]
    actor_count = 2 if guard_training_mels is None else 1
    if len({row["actor"] for row in eligible}) != actor_count or len({row["id"] for row in eligible}) != len(eligible):
        raise ValueError("Keep every registered training group and one exposure per admitted recording")
    teacher = phone_teacher(Path(plan["teacher"]["path"]), input_file(plan["teacher"]))
    if args.window_clock:
        from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets

        if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
            raise ValueError("Scheduled phonetic search requires the original audited Talker code")
        verify_speech_assets(args.model, audit)
        packet_renderer = original_packet_renderer(args, plan["mels"])
    else:
        packet_renderer = None
        hift, source = load_model(args.upstream, audit, args.weights, seed=20261213)
    protect = WhisperVoicingGuard(guard)
    if opening_frames is None:
        smoothing = torch.from_numpy(smooth_spectral_weights({"eye": np.eye(basis.shape[0])}, spectral["smoothing_mel_bins"])["eye"])
    controls = 2 if basis is None else basis.shape[1]

    def example(row):
        identity = row["id"]
        entry = by_id[identity]
        path = Path(plan["mels"]["path"]).parent / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"A native training mel changed: {identity}")
        original = torch.from_numpy(np.load(path, allow_pickle=False)).float()
        if packet_renderer is not None:
            render, stock = packet_renderer(entry, original)
        else:
            with torch.no_grad():
                stock, excitation = vocode(hift, source, original)

            def render(mel):
                if args.native_excitation_grid:
                    return vocode(hift, source, mel)[0]
                return hift.decode(x=mel.unsqueeze(0), s=excitation, finalize=True).squeeze(0)

            with torch.no_grad():
                torch.testing.assert_close(render(original), stock, rtol=0, atol=0)
        if opening_frames is None:
            residual = spectral_update(original, weights, spectral, protect, basis, smoothing)
            transform = None
        else:
            residual = opening_update(original, weights, spectral, protect, basis, opening_frames)
            transform = add_spectral_change
        phonetics = phonetic_loss(teacher, render, original, stock, plan["strengths"],
                                  lexical=lexical_targets.get(identity), apply_change=transform)

        def losses(params):
            return phonetics(residual(params))

        zero = torch.zeros(controls, dtype=torch.float64)
        if args.native_excitation_grid:
            with torch.no_grad():
                anchor = residual(zero)
                norm = anchor.norm().item()
                if not np.isfinite(norm) or norm <= 0.:
                    raise ValueError(f"Invalid baseline spectral correction for {identity}")
                return Example(identity, row["actor"], scripts[identity], norm, losses,
                               residual, phonetics(anchor), None, None)
        zero.requires_grad_(True)
        baseline = losses(zero)
        gradient = torch.stack([torch.autograd.grad(value, zero, retain_graph=index == 0)[0]
                                for index, value in enumerate(baseline)])
        norm = residual(zero).norm()
        norm_gradient, = torch.autograd.grad(norm.log(), zero)
        if not all(torch.isfinite(value).all() for value in (baseline, gradient, norm_gradient)):
            raise ValueError(f"A phonetic derivative was nonfinite: {identity}")
        return Example(identity, row["actor"], scripts[identity], norm.item(), losses, residual,
                       baseline.detach(), gradient, norm_gradient)

    examples = []
    for done, row in enumerate(eligible, 1):
        examples.append(example(row))
        phase = "prepare" if args.native_excitation_grid else "gradients"
        print(f"{phase} {done}/{len(eligible)}", flush=True)
    return examples


def actor_weights(examples):
    count = Counter(row.actor for row in examples)
    return [1.0 / (len(count) * count[row.actor]) for row in examples]


def fit_direction(examples):
    weights = actor_weights(examples)
    gradient = sum(row.gradient * weight for row, weight in zip(examples, weights, strict=True))
    norm = sum(row.norm_gradient * weight for row, weight in zip(examples, weights, strict=True))
    tangent = gradient - ((gradient @ norm) / norm.square().sum().clamp_min(1e-16))[:, None] * norm
    direction = common_descent(*tangent)
    if not (tangent @ direction > 0).all():
        return torch.zeros_like(direction)
    return -direction / direction.abs().max()


@torch.no_grad()
def assess(examples, direction, radius):
    update = direction * radius
    weights = actor_weights(examples)
    parent = sum(row.baseline * weight for row, weight in zip(examples, weights, strict=True))
    result = sum(row.losses(update) * weight for row, weight in zip(examples, weights, strict=True))
    shifts = [abs(row.residual(update).norm().item() / row.residual_norm - 1) for row in examples]
    return {"parent": parent.tolist(), "candidate": result.tolist(), "max_norm_shift": max(shifts)}


def search_directions(basis, paired_bands=False):
    axes = torch.eye(basis.shape[1], dtype=basis.dtype)
    directions = [*axes, *(-axes)]
    if paired_bands:
        directions.extend((left * sign_left + right * sign_right) / 2
                          for left, right in combinations(axes, 2)
                          for sign_left, sign_right in product((1, -1), repeat=2))
    return torch.stack(directions)


def measure_grid(examples, directions, *, radius=max(RADII)):
    """Save the original packet scores so the same directions can be checked on more scripts."""
    scores = []
    with torch.no_grad():
        for done, case in enumerate(examples, 1):
            candidates = [case.losses(direction * radius).tolist() for direction in directions]
            shifts = [abs(case.residual(direction * radius).norm().item() / case.residual_norm - 1)
                      for direction in directions]
            scores.append({"id": case.identity, "actor": case.actor, "script": case.script, "parent": case.baseline.tolist(),
                           "candidates": candidates, "norm_shifts": shifts})
            print(f"grid {done}/{len(examples)}", flush=True)
    return scores


def select_grid(rows, directions, selection, *, radius=max(RADII)):
    """Apply the original actor-balanced, script-grouped gate to measured packet scores."""
    baseline = torch.tensor([row["parent"] for row in rows], dtype=torch.float32)
    measured = torch.tensor([row["candidates"] for row in rows], dtype=baseline.dtype)
    norm_shift = torch.tensor([row["norm_shifts"] for row in rows], dtype=torch.float64)
    if (baseline.ndim != 2 or measured.shape != (len(rows), len(directions), baseline.shape[-1])
            or norm_shift.shape != measured.shape[:2]
            or not all(torch.isfinite(value).all() for value in (baseline, measured, norm_shift))):
        raise ValueError("The original-excitation band search requires complete finite scores")

    def score(indices):
        actors = [rows[i]["actor"] for i in indices]
        counts = Counter(actors)
        weights = baseline.new_tensor([1.0 / (len(counts) * counts[actor]) for actor in actors])
        parent = torch.einsum("i,is->s", weights, baseline[indices])
        candidates = torch.einsum("i,ids->ds", weights, measured[indices])
        shifts = norm_shift[indices].amax(dim=0)
        return parent, candidates, shifts

    def select(parent, candidates, shifts):
        eligible = (candidates < parent).all(dim=1) & (shifts <= MAX_NORM_SHIFT)
        if eligible.any():
            ratios = candidates / parent
            rank = ratios.amax(dim=1) if selection == "maximin" else ratios.mean(dim=1)
            return rank.masked_fill(~eligible, torch.inf).argmin().item()
        return None

    groups = [row["script"] for row in rows]
    folds = []
    for index, (learn, check) in enumerate(GroupKFold(n_splits=4).split(rows, groups=groups), 1):
        selected = select(*score(learn))
        parent, candidates, shifts = score(check)
        result = (parent.tolist(), 0.0) if selected is None else (candidates[selected].tolist(), shifts[selected].item())
        folds.append({"held_scripts": [rows[i]["id"] for i in check], "direction": selected,
                      "parent": parent.tolist(), "candidate": result[0], "max_norm_shift": result[1]})
        print(f"fold {index}/4", flush=True)
    pooled_parent = np.mean([row["parent"] for row in folds], axis=0)
    pooled_candidate = np.mean([row["candidate"] for row in folds], axis=0)
    pooled_shift = max(row["max_norm_shift"] for row in folds)
    parent, candidates, shifts = score(list(range(len(rows))))
    selected = select(parent, candidates, shifts)
    if not (np.all(pooled_candidate < pooled_parent) and pooled_shift <= MAX_NORM_SHIFT):
        selected = None
    return {"scope": "Full native HiFT excitation with six-band coordinate search in four training-script folds",
            "selection": selection,
            "folds": folds, "pooled": [{"radius": radius, "parent": pooled_parent.tolist(),
                                        "candidate": pooled_candidate.tolist(), "max_norm_shift": pooled_shift,
                                        "eligible": selected is not None}],
            "grid": {"directions": directions.tolist(), "parent": parent.tolist(), "candidates": candidates.tolist(),
                     "norm_shifts": shifts.tolist(), "selected_direction": selected, "script_scores": rows}}, (
            directions[selected] * radius if selected is not None else None
    )


def band_search(examples, basis, paired_bands=False, selection="mean", *, directions=None):
    if directions is None:
        directions = search_directions(basis, paired_bands)
    return select_grid(measure_grid(examples, directions), directions, selection)


def planned_directions(reference, basis):
    rows = torch.as_tensor(reference["directions"], dtype=basis.dtype)
    if (reference["radius"] != max(RADII) or rows.ndim != 2 or rows.shape[1] != basis.shape[1]
            or not len(rows) or not torch.isfinite(rows).all() or not (rows.abs().sum(dim=1) > 0.).all()
            or not (rows.abs().sum(dim=1) <= 1.).all() or len(torch.unique(rows, dim=0)) != len(rows)):
        raise ValueError("The signed direction plan must preserve the registered radius and spectral update bound")
    return rows


def verify_parent_fit(plan, adapter, checkpoint):
    admission = adapter.get("admission_sha256")
    if admission is None and "adapter_provenance" in plan:
        provenance = input_file(plan["adapter_provenance"])
        if (adapter["registration_sha256"] != plan["adapter_provenance"]["sha256"]
                or provenance["mels"] != plan["mels"]):
            raise ValueError("The prior packet fit used a different original waveform registration")
        admission = provenance["admission"]["sha256"]
    if (digest(checkpoint) != adapter["weights_sha256"] or admission != plan["admission"]["sha256"]
            or adapter["plan_sha256"] != plan["spectral"]["sha256"]):
        raise ValueError("Keep the registered guarded spectral baseline")


def fit(args):
    if args.window_clock:
        if (not args.native_excitation_grid or not args.gpu or not args.gpu.startswith("GPU-")
                or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1):
            raise ValueError("Scheduled phonetic search requires grid scoring and exactly one reserved CUDA GPU")
        fraction = args.memory_mib * 1024 ** 2 / torch.cuda.get_device_properties(0).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("The scheduled search budget must fit inside its reserved GPU")
        torch.cuda.set_per_process_memory_fraction(fraction)
    elif os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise ValueError("Use CPU for the direct acoustic objective")
    torch.set_num_threads(3)
    plan = read_pinned(args.registration, args.registration_sha256)
    if len(plan["strengths"]) != 2 or not 0 < plan["strengths"][0] < plan["strengths"][1]:
        raise ValueError("Use the two registered positive strengths")
    adapter, spectral = (input_file(plan[key]) for key in ("adapter", "spectral"))
    checkpoint = Path(plan["adapter"]["path"]).parent / "spectral-residual.npz"
    verify_parent_fit(plan, adapter, checkpoint)
    with np.load(checkpoint, allow_pickle=False) as weights:
        weights = {key: weights[key] for key in ("coef", "bias")}
    basis = band_basis()
    direction_plan = read_pinned(args.direction_plan, args.direction_plan_sha256) if args.direction_plan else {}
    directions = planned_directions(direction_plan, basis) if args.direction_plan else None
    opening_frames = direction_plan.get("opening_fade_frames")
    if opening_frames is not None:
        if not (args.window_clock and args.opening_lexical and type(opening_frames) is int and opening_frames > 0):
            raise ValueError("An opening fade requires a positive native frame count and all six packet objectives")
        timing = input_file(direction_plan["timing_evidence"])
        if (opening_frames * .02 not in timing["fade_durations_s"]
                or timing["parent_registration_sha256"] != args.registration_sha256
                or timing["lexical_plan_sha256"] != args.lexical_plan_sha256):
            raise ValueError("The opening fade must come from the same pinned native fitting transcripts")
    lexical_targets, lexical_coverage = {}, []
    if args.lexical_plan:
        lexical_spec = read_pinned(args.lexical_plan, args.lexical_plan_sha256)
        lexical_targets, lexical_coverage = register_lexical_targets(
            lexical_spec, plan, args.training_plan_sha256, opening_objective=args.opening_lexical,
        )
    examples = collect_examples(args, plan, spectral, weights, basis, lexical_targets, opening_frames)
    receipt = {"inputs": "native-input", "registration_sha256": args.registration_sha256,
               "training_plan_sha256": args.training_plan_sha256, "plan_sha256": plan["spectral"]["sha256"],
               "admission_sha256": plan["admission"]["sha256"],
               "parent_weights_sha256": digest(checkpoint), "scripts": len(examples), "max_norm_shift": MAX_NORM_SHIFT}
    if args.native_excitation_grid:
        result, update = band_search(examples, basis, paired_bands=args.paired_bands,
                                     selection=args.band_selection, directions=directions)
        if args.direction_plan:
            result["direction_plan_sha256"] = args.direction_plan_sha256
        if args.window_clock:
            result.update(scope="Original native packet PCM band search in four training-script folds",
                          original_pcm_exact=len(examples), window_clock_sha256=args.window_clock_sha256,
                          stock_source_sha256=args.stock_source_sha256, gpu_uuid=args.gpu, allocator_mib=args.memory_mib)
        if lexical_targets:
            result.update(scope="Original packet PCM with phonetic retention and transcript phone targets",
                          lexical_plan_sha256=args.lexical_plan_sha256, lexical_coverage=lexical_coverage,
                          metrics=["phone_drift_half", "phone_drift_unit", "lexical_nll_half", "lexical_nll_unit"])
            if args.opening_lexical:
                result["metrics"].extend(("opening_lexical_nll_half", "opening_lexical_nll_unit"))
        if opening_frames is not None:
            result.update(scope="Causal opening spectral update scored as original native packet PCM",
                          opening_fade_frames=opening_frames, timing_sha256=direction_plan["timing_evidence"]["sha256"])
        receipt.update(result)
        save_fit(args.out, receipt, weights, basis, update, max(RADII))
        return
    groups = [row.script for row in examples]
    folds = []
    for index, (learn, check) in enumerate(GroupKFold(n_splits=4).split(examples, groups=groups), 1):
        fitting, checking = [examples[i] for i in learn], [examples[i] for i in check]
        direction = fit_direction(fitting)
        scores = [{"radius": radius, **assess(checking, direction, radius)} for radius in RADII]
        folds.append({"held_scripts": [row.identity for row in checking], "scores": scores})
        print(f"fold {index}/4", flush=True)
    pooled = []
    for radius in RADII:
        rows = [row for fold in folds for row in fold["scores"] if row["radius"] == radius]
        parent = np.mean([row["parent"] for row in rows], axis=0)
        candidate = np.mean([row["candidate"] for row in rows], axis=0)
        max_shift = max(row["max_norm_shift"] for row in rows)
        pooled.append({"radius": radius, "parent": parent.tolist(), "candidate": candidate.tolist(),
                       "mean_ratio": float(np.mean(candidate / parent)), "max_norm_shift": max_shift,
                       "eligible": bool(np.all(candidate < parent) and max_shift <= MAX_NORM_SHIFT)})
    best = min((row for row in pooled if row["eligible"]), key=lambda row: row["mean_ratio"], default=None)
    receipt.update(scope="Shared phonetic loss update with four held training-script folds and fixed HiFT excitation",
                   folds=folds, pooled=pooled)
    update = fit_direction(examples) * best["radius"] if best else None
    save_fit(args.out, receipt, weights, basis, update, best["radius"] if best else None)


def save_fit(out, receipt, weights, basis, update, radius):
    out.mkdir(mode=0o700)
    receipt["selected_radius"] = radius if update is not None else None
    if update is not None:
        if basis is None:
            updated = weights
            receipt["opening_contrast"] = update.tolist()
        else:
            gains = (1 + basis @ update).numpy()
            updated = scaled_weights(weights, gains)
            if "opening_fade_frames" in receipt:
                updated = {**weights, **{f"opening_{name}": value for name, value in updated.items()}}
            receipt["band_gains"] = gains.tolist()
        path = out / "spectral-residual.npz"
        np.savez(path, **updated)
        receipt["weights_sha256"] = digest(path)
    write_json(out / "fit.json", receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "training-plan", "upstream", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "training-plan"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--native-excitation-grid", action="store_true",
                        help="Choose a bounded band update by directly scoring original HiFT output")
    parser.add_argument("--paired-bands", action="store_true",
                        help="Include two half-radius band changes with independent signs")
    parser.add_argument("--band-selection", choices=("mean", "maximin"), default="mean",
                        help="Rank eligible directions by mean or worst relative training objective")
    for name in ("window-clock", "stock", "model", "ready-file", "lexical-plan"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--lexical-plan-sha256")
    parser.add_argument("--opening-lexical", action="store_true")
    parser.add_argument("--direction-plan", type=Path)
    parser.add_argument("--direction-plan-sha256")
    parser.add_argument("--window-clock-sha256")
    parser.add_argument("--stock-source-sha256")
    parser.add_argument("--gpu")
    parser.add_argument("--memory-mib", type=int)
    options = parser.parse_args()
    if options.window_clock and not all((options.window_clock_sha256, options.stock_source_sha256, options.stock, options.model,
                                         options.ready_file, options.gpu, options.memory_mib)):
        parser.error("Scheduled search requires the pinned window clock, model, stock, readiness file and GPU scope")
    if options.lexical_plan and (not options.window_clock or not options.lexical_plan_sha256):
        parser.error("Transcript phone targets require the pinned lexical plan and native packet search")
    if options.opening_lexical and not options.lexical_plan:
        parser.error("Opening-word retention requires the registered transcript phone targets")
    if options.direction_plan and (not options.native_excitation_grid or not options.direction_plan_sha256):
        parser.error("A direction plan requires its SHA-256 and native packet search")
    if options.paired_bands and not options.native_excitation_grid:
        parser.error("Paired band changes require the original-excitation grid search")
    if options.band_selection != "mean" and not options.native_excitation_grid:
        parser.error("Band selection requires the original-excitation grid search")
    fit(options)
