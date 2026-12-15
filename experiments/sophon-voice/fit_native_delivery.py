"""Fit native utterance-level delivery conditions on paired human frame targets."""

import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import importlib
import json
import os
from pathlib import Path
from random import Random
import sys

from safetensors.torch import load_file, save
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fit_talker_code_targets import emit
from hift_reference_oracle import sha256, verify
from training_suite.training.sophon_voice import affect_strength
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.talker import refine_from_zero, teacher_forced_frames


GUARDED_PITCH_STRENGTHS = (.5, 1., 1.5)
PITCH_REPLAY_GUARDS = ("replay_code_loss", "replay_opening_code_loss", "pitch_near_mean_abs_shift_st")
GRADED_STRENGTHS = (.5, 1., 1.5)
LEXICAL_GUARDS = ("replay_code_loss", "replay_opening_code_loss")


class DeliveryConditions(nn.Module):
    """Learn style inputs and a small residual in the Talker's global condition space."""

    def __init__(self, model, style_count, *, graded=False):
        super().__init__()
        inputs = model.para_up[0].in_features
        self.prototypes = nn.Parameter(torch.zeros(style_count, inputs, device=model.mu.device))
        self.residual = nn.Parameter(torch.zeros(style_count, model.bos.numel(), device=model.mu.device))
        if graded:
            self.curvature = nn.Parameter(torch.zeros_like(self.residual))

    def forward(self, model):
        baseline = model.para_up(torch.zeros_like(self.prototypes[:1]))
        return model.para_up(self.prototypes) - baseline + self.residual


def read_targets(args):
    verify(args.registration, args.registration_sha256)
    verify(args.targets, args.targets_sha256)
    registration = json.loads(args.registration.read_bytes())
    target_summary = json.loads(args.targets.read_bytes())
    if (target_summary["audit_sha256"] != args.audit_sha256
            or target_summary["pairs_sha256"] != registration["pairs_sha256"]
            or target_summary["word_clock_sha256"] != registration["word_clock_sha256"]):
        raise ValueError("native recovery and style registration do not share the same sources")
    rows = {item["pair"]["id"]: item for item in target_summary["rows"]}
    links = registration["links"]
    groups = registration["groups"]
    ordered_ids = groups["train"] + groups["validation"]
    if (len(ordered_ids) != len(set(ordered_ids)) or set(rows) != set(ordered_ids)
            or set(links) != set(rows) or target_summary["completed"] != len(rows)):
        raise ValueError("the fit must use all rows of the registered optimizer split")
    text_groups = [{links[key]["text_sha256"] for key in keys} for keys in groups.values()]
    if text_groups[0] & text_groups[1]:
        raise ValueError("the optimizer evaluation and fit rows share scripts")
    return rows, links, groups


def load_example(row, target_folder):
    pair = row["pair"]
    fitted = target_folder / row["fitted_file"]
    if fitted.name != f"{pair['id']}.safetensors" or fitted.parent != target_folder:
        raise ValueError("unexpected native target filename")
    paths = {"frames": (fitted, row["fitted_sha256"]),
             "memory": (Path(pair["compiled_text_file"]), pair["compiled_text_sha256"]),
             "human": (Path(pair["human_features"]), pair["human_features_sha256"])}
    for path, digest in paths.values():
        verify(path, digest)
    frames = load_file(paths["frames"][0])["frames"].contiguous()
    prepared = load_file(paths["memory"][0])
    codes = load_file(paths["human"][0])["speech_token"].flatten().long()
    clock = pair["text_alignment"]
    cursors = clock["training_target_cursors"]
    if (clock["training_target_clock"] != "word-anchored" or len(cursors) != len(frames)
            or codes.numel() != pair["target_codes"] or len(frames) != pair["target_frames"]
            or "text_condition" in prepared):
        raise ValueError("expected word-anchored targets from an original neutral reference")
    return frames, prepared["text_memory"], codes, clock


def load_native_replay(pair):
    path = Path(pair["native_latent_file"])
    verify(path, pair["native_latent_sha256"])
    frames = load_file(path)["frames"].contiguous()
    clock = pair["text_alignment"]
    cursors = clock["pre_step_cursors"]
    if len(frames) != pair["native_frames"] or len(frames) != len(cursors) or not len(frames):
        raise ValueError("native retention replay needs the complete original cursor trace")
    return frames, cursors


def decode(model, spec, frames, memory, clock, cursors, condition):
    final_cursor = len(clock["token_ids"]) - 1
    actual = torch.tensor([*cursors, final_cursor], device="cuda")
    teacher = torch.cat((frames, frames[-1:]))
    count = len(teacher)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decoded = teacher_forced_frames(
            model, memory[None], torch.zeros((1, len(memory)), dtype=torch.bool, device="cuda"),
            torch.tensor([clock["text_context_length"]], device="cuda"), teacher[None],
            torch.ones((1, count), dtype=torch.bool, device="cuda"), actual[None],
            torch.tensor([clock["register"]], device="cuda"), spec.sinus(count, model.bos.numel(), "cuda"),
            lookahead=spec.LA, condition=condition[None] if condition is not None else None,
        )
    return decoded, actual


def projected_frames(model, spec, decoded, *, training):
    hidden, base = decoded.hidden[0, :-1], decoded.base_frames[0, :-1]

    def native_refinement(hidden_states, base_frames):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return refine_from_zero(model.fm, hidden_states, base_frames, steps=spec.FNSTEP)

    return (checkpoint(native_refinement, hidden, base, use_reentrant=False) if training
            else native_refinement(hidden, base))


def objective(model, spec, adapter, example, condition, *, training, pitch=None, separate_native=False,
              neutral_anchor=None, strength=1.):
    target, memory, codes, clock = example
    frames, memory, codes = (tensor.cuda() for tensor in (target, memory, codes))
    decoded, actual = decode(model, spec, frames, memory, clock, clock["training_target_cursors"], condition)
    predicted = projected_frames(model, spec, decoded, training=training)
    target_frames = frames if neutral_anchor is None else torch.lerp(neutral_anchor.to(frames), frames, strength)
    latent = F.smooth_l1_loss(predicted / model.sd, target_frames / model.sd)
    logits, _, _ = emit(adapter, predicted, len(codes))
    lexical = F.cross_entropy(logits, codes)
    advance = decoded.advance_logits[0, :-1].softmax(-1) @ torch.arange(model.adv.out_features, device="cuda").float()
    progress = advance.cumsum(0).clamp(max=len(clock["token_ids"]) - 1)
    desired = actual[1:].float()
    timing = (F.relu(desired - progress) + F.relu(progress - desired - 1)).mean()
    # The extra teacher step uses the last emitted frame. Only that step should stop.
    stop = decoded.stop_logits[0]
    ending = .5 * (F.softplus(stop[:-1]).mean() + F.softplus(-stop[-1]))
    loss = latent + .15 * lexical + .25 * timing + .15 * ending
    terms = {"latent_loss": latent, "code_loss": lexical, "cursor_error": timing, "stop_loss": ending,
             "code_exact": (logits.argmax(-1) == codes).sum(), "code_total": len(codes)}
    if separate_native:
        terms["native_loss"] = loss
    if pitch is not None:
        acoustic, acoustic_terms = pitch(predicted)
        loss = loss + acoustic
        terms.update(acoustic_terms)
    return loss, terms


def native_retention(model, spec, replay, example, condition):
    frames, cursors = replay
    _, memory, _, clock = example
    return decode(model, spec, frames.cuda(), memory.cuda(), clock, cursors, condition)[0]


def retention_loss(model, native, conditioned):
    latent = F.smooth_l1_loss(conditioned.base_frames[:, :-1] / model.sd, native.base_frames[:, :-1] / model.sd)
    cursor = F.kl_div(conditioned.advance_logits[0].log_softmax(-1), native.advance_logits[0].softmax(-1),
                      reduction="batchmean")
    stop = conditioned.stop_logits[0]
    ending = .5 * (F.softplus(stop[:-1]).mean() + F.softplus(-stop[-1]))
    total = .2 * latent + .25 * cursor + .15 * ending
    return total, {"replay_latent_loss": latent, "replay_cursor_loss": cursor, "replay_stop_loss": ending}


def read_lexical_replay(args, rows):
    if args.lexical_replay is None:
        return {}
    verify(args.lexical_replay, args.lexical_replay_sha256)
    registered = json.loads(args.lexical_replay.read_bytes())
    sources = registered["rows"]
    if (registered["targets_sha256"] != args.targets_sha256
            or set(sources) != {row["pair"]["native_latent_sha256"] for row in rows.values()}):
        raise ValueError("native code replay does not bind the registered optimizer targets")
    return sources


def prepare_lexical_anchor(model, spec, adapter, frames, native, source):
    count, opening = source["code_count"], source["opening_code_count"]
    if not 0 <= opening <= count or count < 1:
        raise ValueError("invalid native lexical replay clock")
    predicted = projected_frames(model, spec, native, training=False)
    logits, _, _ = emit(adapter, frames, count)
    if len(logits) != count:
        raise ValueError("the native replay clock disagrees with the original E2 code count")
    prefix = torch.arange(count, device=frames.device) < opening
    return frames, predicted, logits.log_softmax(-1), prefix


def lexical_replay_loss(adapter, predicted, anchor):
    frames, prior, code_targets, prefix = anchor
    logits, _, _ = emit(adapter, frames + (predicted - prior), len(code_targets))
    divergence = F.kl_div(logits.log_softmax(-1), code_targets, reduction="none", log_target=True).sum(-1)
    weight = 1 + prefix.float()
    replay = (weight * divergence).sum() / weight.sum()
    opening = (divergence * prefix).sum() / prefix.sum().clamp_min(1)
    return .35 * replay, {"replay_code_loss": replay, "replay_opening_code_loss": opening}


def read_native_pitch_trajectories(args, rows, links, groups, contexts):
    from audit_opening_breath import read_pinned

    source = read_pinned(args.native_pitch_trajectories, args.native_pitch_trajectories_sha256)
    expected = {"optimizer": args.registration_sha256, "targets": args.targets_sha256, "pitch": args.pitch_targets_sha256}
    if any(source["sources"][name] != pin for name, pin in expected.items()):
        raise ValueError("emitted pitch trajectories must match this optimizer split and recordings")
    cohort = {key: name for name, ids in groups.items() for key in ids}
    examples = source["examples"]
    if examples.keys() != contexts.keys():
        raise ValueError("emitted pitch supervision must include all registered voiced examples")
    for key, example in examples.items():
        pair = rows[key]["pair"]
        link = links[key]
        trajectory = source["trajectories"][example["trajectory"]]
        if (example["cohort"], example["style"], example["script_sha256"], example["trajectory"]) != (
                cohort[key], link["style"], link["text_sha256"], link["native_reference"]):
            raise ValueError(f"emitted pitch example changed its optimizer cohort or trajectory: {key}")
        if (trajectory["latent_sha256"] != pair["native_latent_sha256"] or trajectory["path"] != pair["native_latent_file"]
                or trajectory["samples"] % 960):
            raise ValueError(f"emitted pitch example changed its native frame source or mel clock: {key}")
        registered = {str(row["word_index"]): row for row in contexts[key]}
        if registered.keys() != example["contexts"].keys():
            raise ValueError(f"emitted pitch example changed its registered word contexts: {key}")
        for index, pitch in example["contexts"].items():
            target = registered[index]
            if (pitch["words"], pitch["windows_s"], pitch["native_st"], pitch["target_st"]) != (
                    target["words"], target["clocks"]["native"], target["pitch"]["native"]["relative_semitones"],
                    target["pitch"]["human_directed"]["relative_semitones"]):
                raise ValueError(f"emitted pitch example changed registered pitch supervision: {key}/{index}")
    return source


def initialize_conditions(controls, args, audit, styles):
    from audit_opening_breath import read_pinned

    parent = read_pinned(args.initial_fit, args.initial_fit_sha256)
    if (parent["styles"] != styles or parent["audit_sha256"] != args.audit_sha256
            or parent["voice_sha256"] != audit["conditioning"]["sha256"] or not parent["best"]):
        raise ValueError("initial conditions must match the original style list, Talker and voice")
    path = args.initial_fit.parent / "conditions.safetensors"
    verify(path, parent["best"]["condition_sha256"])
    tensors = load_file(path)
    initial = tensors["global_condition"]
    if initial.shape != controls.residual.shape or not torch.isfinite(initial).all():
        raise ValueError("initial conditions changed native geometry")
    curve = None
    if getattr(args, "inherit_strength_curve", False):
        curve = tensors.get("strength_curvature")
        if (parent.get("graded_latent_strengths") != list(GRADED_STRENGTHS) or curve is None
                or curve.shape != controls.curvature.shape or not torch.isfinite(curve).all()):
            raise ValueError("the pinned initial fit needs the original graded strength geometry")
    with torch.no_grad():
        controls.residual.copy_(initial)
        if curve is not None:
            controls.curvature.copy_(curve)


def save_training_state(path, contract, controls, optimizer, progress):
    state = {"contract": contract, "controls": controls.state_dict(), "optimizer": optimizer.state_dict(),
             "progress": progress, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
    _atomic(path, lambda stream: torch.save(state, stream))


def load_training_state(path, contract, controls, optimizer):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["contract"] != contract:
        raise ValueError("the checkpoint does not match the registered native delivery fit")
    controls.load_state_dict(state["controls"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["progress"]


def fit(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-")
            or torch.cuda.device_count() != 1):
        raise ValueError("the native style fit requires a single exact broker scope")
    torch.set_num_threads(2)
    memory_limit = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(memory_limit)
    torch.manual_seed(args.seed)
    verify(args.audit, args.audit_sha256)
    audit = json.loads(args.audit.read_bytes())
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the native Talker source differs from the audited commit")
    verify_speech_assets(args.model, audit)
    rows, links, groups = read_targets(args)
    lexical_sources = read_lexical_replay(args, rows)
    pitch_targets = getattr(args, "pitch_targets", None)
    phrase_fit = getattr(args, "phrase_fit", None)
    phrase_balance = getattr(args, "phrase_balance", None)
    phrase_group_diagnostic = getattr(args, "phrase_group_diagnostic", None)
    phrase_waveform_guard = getattr(args, "phrase_waveform_guard", None)
    phrase_batch = getattr(args, "phrase_batch", None)
    guarded_pitch = getattr(args, "guarded_native_pitch", False)
    graded = getattr(args, "graded_latent_response", False)
    guarded_graded = getattr(args, "guard_graded_lexical", False)
    condition_space = phrase_balance or guarded_pitch or guarded_graded
    phrase_absolute_error = getattr(args, "phrase_absolute_error", False)
    phrase_error_options = {"absolute_error": True} if phrase_absolute_error else {}
    native_pitch = None
    styles = sorted({entry["style"] for entry in links.values()})
    by_style = {name: i for i, name in enumerate(styles)}
    source_keys = groups["train"] if phrase_group_diagnostic else rows
    if phrase_waveform_guard:
        import guard_phrase_waveform as waveform_guard

        guard_registration = waveform_guard.read_registration(args, rows, links, groups, styles)
        source_keys = () if guard_registration["phase_direction_audit"] else guard_registration["proposal"]
    sources = {key: load_example(rows[key], args.targets.parent) for key in source_keys}
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    if pitch_targets:
        import native_delivery_pitch as acoustic_pitch

        pitch_contexts = acoustic_pitch.read_contexts(pitch_targets, args.pitch_targets_sha256, rows, links)
        if args.native_pitch_trajectories:
            native_pitch = read_native_pitch_trajectories(args, rows, links, groups, pitch_contexts)
        coverage = {name: sum(len(pitch_contexts[key]) for key in ids if key in pitch_contexts)
                    for name, ids in groups.items()}
        if not all(coverage.values()):
            raise ValueError("both optimizer splits require registered pitch contexts")
        print(json.dumps({"registered_pitch_contexts": coverage}), flush=True)
        engine, core = acoustic_pitch.load_engine(args.model)
        model_module, model, adapter = engine.S, core.m, core.m2
    else:
        model_module = importlib.import_module("talker220_model")
        model, _ = model_module.load(str(args.model), "cuda")
        model.eval().requires_grad_(False)
        adapter = _load_adapter(args.upstream, args.model / "e2/config.json", args.model / "e2/model.safetensors",
                                audit, torch.device("cuda"))
    if phrase_fit:
        import native_phrase_delivery as acoustic_phrase

        phrase = acoustic_phrase.read_phrase_inputs(args, rows, links, groups, styles, core)
    controls = DeliveryConditions(model, len(styles), graded=graded)
    if args.initial_fit:
        initialize_conditions(controls, args, audit, styles)
    if phrase_group_diagnostic:
        import phrase_group_gradients as grouped

        grouped_baseline, grouped_exclusions = grouped.verify_registration(args, links=links)
    if phrase_balance:
        import phrase_common_descent as balanced

        balanced.verify_registration(args)
    if guarded_pitch or guarded_graded:
        from phrase_common_descent import common_direction

    if condition_space:
        # The optimizer must apply the verified direction in condition space without momentum or rescaling.
        controls.prototypes.requires_grad_(False)
        parameters = [controls.residual, controls.curvature] if guarded_graded else [controls.residual]
        optimizer = torch.optim.SGD(parameters, lr=args.rate, foreach=False)
    else:
        optimizer = torch.optim.AdamW(controls.parameters(), lr=args.rate, foreach=False)
    if phrase_batch:
        import phrase_batch_descent as batch_descent

        batch_width, batch_aggregation, batch_pitch_guard = batch_descent.verify_registration(args)
    replay, references = {}, {}
    def prepare_replay(keys):
        with torch.no_grad():
            for key in keys:
                pair = rows[key]["pair"]
                capture = pair["native_latent_sha256"]
                if capture not in references:
                    native = load_native_replay(pair)
                    reference = native_retention(model, model_module, native, sources[key], None)
                    anchor = (prepare_lexical_anchor(model, model_module, adapter, native[0].cuda(), reference,
                                                     lexical_sources[capture]) if lexical_sources else None)
                    references[capture] = (native, reference, anchor)
                replay[key] = references[capture]

    if args.native_replay:
        prepare_replay(source_keys)
    weights = Counter(links[key]["style"] for key in groups["train"])
    contract = {"audit_sha256": args.audit_sha256, "targets_sha256": args.targets_sha256,
                "registration_sha256": args.registration_sha256, "trainer_sha256": sha256(Path(__file__)),
                "styles": styles, "seed": args.seed, "learning_rate": args.rate,
                "native_replay": args.native_replay,
                "native_lexical_replay_sha256": args.lexical_replay_sha256,
                "epochs_planned": args.epochs, "torch_version": str(torch.__version__),
                "cuda_capability": list(torch.cuda.get_device_capability()),
                "checkpoint_every": args.checkpoint_every,
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "groups": {name: len(ids) for name, ids in groups.items()},
                "native_model_revision": audit["model"]["revision"], "voice_sha256": audit["conditioning"]["sha256"]}
    if pitch_targets:
        contract.update(pitch_targets_sha256=args.pitch_targets_sha256, pitch_contexts=coverage,
                        pitch_source_sha256=sha256(Path(acoustic_pitch.__file__)),
                        pitch_loss_weight=acoustic_pitch.PITCH_LOSS_WEIGHT)
    if args.initial_fit:
        contract["initial_fit_sha256"] = args.initial_fit_sha256
    if getattr(args, "inherit_strength_curve", False):
        contract["inherit_strength_curve"] = True
    if native_pitch:
        contract["native_pitch_trajectories_sha256"] = args.native_pitch_trajectories_sha256
    if guarded_pitch:
        contract.update(guarded_native_pitch_strengths=list(GUARDED_PITCH_STRENGTHS),
                        guarded_native_pitch_validation=list(PITCH_REPLAY_GUARDS))
    if graded:
        contract.update(graded_latent_strengths=list(GRADED_STRENGTHS), graded_lexical_guards=list(LEXICAL_GUARDS),
                        strength_implementation_sha256=sha256(Path(affect_strength.__file__)))
    if guarded_graded:
        contract["graded_lexical_common_descent"] = True
        contract["graded_lexical_solver_sha256"] = sha256(Path(sys.modules[common_direction.__module__].__file__))
    if phrase_fit:
        contract.update(phrase_fit_sha256=args.phrase_fit_sha256, phrase_loss_weight=acoustic_phrase.LOSS_WEIGHT,
                        phrase_source_sha256=sha256(Path(acoustic_phrase.__file__)))
    if phrase_absolute_error:
        contract["phrase_training_error"] = "scaled absolute voicing, energy and word pitch errors"
    if phrase_balance:
        contract.update(phrase_balance_sha256=args.phrase_balance_sha256,
                        phrase_solver_sha256=sha256(Path(balanced.__file__)),
                        optimizer="condition-space SGD with a common descent direction")
    if phrase_group_diagnostic:
        contract["phrase_group_diagnostic_sha256"] = args.phrase_group_diagnostic_sha256
    if phrase_waveform_guard:
        contract.update(phrase_waveform_guard_sha256=args.phrase_waveform_guard_sha256,
                        phrase_waveform_source_sha256=sha256(Path(waveform_guard.__file__)))
    if phrase_batch:
        contract.update(
            phrase_batch_sha256=args.phrase_batch_sha256,
            phrase_batch_source_sha256=sha256(Path(batch_descent.__file__)),
            max_phrase_batch_cases=batch_width,
            phrase_batch_utterance_aggregation=batch_aggregation,
        )
        if batch_pitch_guard:
            contract["phrase_batch_pitch_protection"] = "both length-interleaved halves"
    if args.checkpoint_review:
        contract["checkpoint_review_sha256"] = args.checkpoint_review_sha256
    contract_path = args.out / "contract.json"
    checkpoint_path = args.out / "training.pt"
    if args.resume and contract_path.exists():
        if json.loads(contract_path.read_bytes()) != contract:
            raise ValueError("resume requires the original native delivery fit contract")
    else:
        _json(contract_path, contract)
    progress = load_training_state(checkpoint_path, contract, controls, optimizer) if checkpoint_path.exists() else None
    _json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})

    @lru_cache(maxsize=6)
    @torch.no_grad()
    def word_pitch_anchor(key):
        if not pitch_targets or native_pitch or key not in pitch_contexts:
            return None
        frames, memory, _, clock = sources[key]
        decoded, _ = decode(model, model_module, frames.cuda(), memory.cuda(), clock,
                            clock["training_target_cursors"], None)
        reference = projected_frames(model, model_module, decoded, training=False)
        return acoustic_pitch.prepare_pitch(engine, core, sources[key], reference, pitch_contexts[key])

    @lru_cache(maxsize=6)
    @torch.no_grad()
    def emitted_pitch_anchor(key):
        if not native_pitch or key not in native_pitch["examples"]:
            return None
        example = native_pitch["examples"][key]
        registered = example["contexts"]
        frames, reference, labels, _ = replay[key][2]
        count = native_pitch["trajectories"][example["trajectory"]]["samples"] // 960
        if len(labels) != count:
            raise ValueError(f"emitted pitch and native lexical replay disagree on the original frame count: {key}")
        contexts = [{"word_index": int(position), "clocks": {"human_directed": row["windows_s"]},
                     "pitch": {"human_directed": {"relative_semitones": row["target_st"]}}}
                    for position, row in registered.items()]
        anchor = acoustic_pitch.prepare_pitch(engine, core, (frames, None, labels, None), reference, contexts)
        if anchor is None:
            return None
        native_st = reference.new_tensor([registered[str(position)]["native_st"] for position in anchor.word_indices],
                                         dtype=torch.float32)
        return anchor, native_st

    @lru_cache(maxsize=96)
    def phrase_anchor(reference_id):
        take, receipt = phrase.anchors[reference_id]
        key = receipt["paired_targets"][0]
        if key not in sources:
            # A scoped fit can omit the sibling style used by the original neutral anchor.
            sources[key] = load_example(rows[key], args.targets.parent)
            prepare_replay((key,))
        native = replay[key][0]
        with torch.enable_grad():
            neutral = torch.zeros_like(model.bos, dtype=torch.float32, requires_grad=True)
            decoded = native_retention(model, model_module, native, sources[key], neutral)
            reference = projected_frames(model, model_module, decoded, training=True).detach()
        return acoustic_phrase.prepare_anchor(engine, core, phrase, take["id"], native[0].cuda(), reference)

    def phrase_error(key, condition, predicted, *, training, waveform):
        anchor = phrase_anchor(Path(rows[key]["pair"]["native_latent_file"]).stem)
        # Validate the same gradient-enabled adapter path used to freeze its neutral reference.
        with torch.enable_grad():
            if not training:
                active = condition.detach().requires_grad_()
                decoded = native_retention(model, model_module, replay[key][0], sources[key], active)
                predicted = projected_frames(model, model_module, decoded, training=True).detach().requires_grad_()
                del decoded
            mel = acoustic_phrase.anchored_mel(engine, core, anchor, predicted, training=training)
            loss, metrics = acoustic_phrase.phrase_loss(phrase, key, anchor, mel, training=training,
                                                       **phrase_error_options)
        if waveform is not None:
            metrics.update(waveform.measure(key, mel, anchor.original_mel, phrase.targets[key][1], training=training))
        return loss, metrics

    @lru_cache(maxsize=6)
    @torch.no_grad()
    def neutral_latent_anchor(key):
        frames, memory, _, clock = sources[key]
        decoded, _ = decode(model, model_module, frames.cuda(), memory.cuda(), clock,
                            clock["training_target_cursors"], None)
        return projected_frames(model, model_module, decoded, training=False)

    def evaluate_case(key, condition, *, training, waveform=None, strength=1.):
        anchor = word_pitch_anchor(key)
        pitch = None
        if anchor is not None:
            def pitch(predicted):
                return acoustic_pitch.pitch_loss(core, anchor, predicted, training=training,
                                                 **phrase_error_options)
        neutral = neutral_latent_anchor(key) if graded and strength != 1 else None
        loss, terms = objective(model, model_module, adapter, sources[key], condition, training=training, pitch=pitch,
                                neutral_anchor=neutral, strength=strength,
                                separate_native=bool(condition_space or phrase_group_diagnostic or waveform is not None))
        if args.native_replay:
            native, reference, anchor = replay[key]
            conditioned = native_retention(model, model_module, native, sources[key], condition)
            extra, measures = retention_loss(model, reference, conditioned)
            loss = loss + extra
            if condition_space or phrase_group_diagnostic or waveform is not None:
                terms["native_loss"] = terms["native_loss"] + extra
            terms.update(measures)
            if anchor is not None:
                predicted = projected_frames(model, model_module, conditioned, training=training)
                extra, measures = lexical_replay_loss(adapter, predicted, anchor)
                loss = loss + extra
                terms.update(measures)
                if phrase_fit:
                    extra, measures = phrase_error(key, condition, predicted, training=training, waveform=waveform)
                    loss = loss + extra
                    terms.update(measures)
                emitted = emitted_pitch_anchor(key)
                if emitted is not None:
                    pitch_anchor, native_st = emitted
                    extra, measures = acoustic_pitch.trajectory_pitch_loss(core, pitch_anchor, predicted, native_st,
                                                                          training=training, strength=strength)
                    loss = loss + extra
                    terms.update(measures)
        return loss, terms

    def train_guarded_pitch(key, condition, regularization):
        gradients, losses = [], []
        for strength in GUARDED_PITCH_STRENGTHS:
            scaled = condition * strength
            loss, terms = evaluate_case(key, scaled, training=True, strength=strength)
            fields = ("native_loss", "replay_code_loss", "replay_opening_code_loss",
                      "pitch_correction_loss", "pitch_preservation_loss")
            objectives = [terms[name] for name in fields if name in terms]
            objectives[0] = objectives[0] + .02 * scaled.square().mean()
            gradients.extend(torch.autograd.grad(value, condition, retain_graph=i + 1 < len(objectives))[0]
                             for i, value in enumerate(objectives))
            losses.append(loss.detach())
        direction, decision = common_direction(torch.stack(gradients))
        return torch.stack(losses).mean() + regularization.detach(), direction, decision

    def train_guarded_strengths(key, index, scale):
        coefficients = torch.stack((controls(model)[index], controls.curvature[index])).detach().requires_grad_()
        gradients, losses = [], []
        for strength in GRADED_STRENGTHS:
            vector = affect_strength.apply_strength(coefficients[0], strength, coefficients[1])
            loss, terms = evaluate_case(key, vector, training=True, strength=strength)
            objectives = (loss + .02 * vector.square().mean(), *(terms[name] for name in LEXICAL_GUARDS))
            gradients.extend(torch.autograd.grad(value, coefficients, retain_graph=number + 1 < len(objectives))[0]
                             for number, value in enumerate(objectives))
            losses.append(objectives[0].detach())
        direction, decision = common_direction(torch.stack(gradients))
        if direction is not None:
            for parameter, update in zip((controls.residual, controls.curvature), direction, strict=True):
                gradient = torch.zeros_like(parameter)
                gradient[index] = update * (scale * update.numel() ** .5)
                parameter.grad = gradient
        return scale * torch.stack(losses).mean(), decision

    def train_case(key):
        style = links[key]["style"]
        style_index = by_style[style]
        scale = len(groups["train"]) / (len(styles) * weights[style])
        if guarded_graded:
            return train_guarded_strengths(key, style_index, scale)
        if graded:
            values = []
            for strength in GRADED_STRENGTHS:
                vector = affect_strength.apply_strength(controls(model)[style_index], strength, controls.curvature[style_index])
                loss, _ = evaluate_case(key, vector, training=True, strength=strength)
                value = scale * (loss + .02 * vector.square().mean()) / len(GRADED_STRENGTHS)
                value.backward()
                values.append(value.detach())
            norm = nn.utils.clip_grad_norm_(controls.parameters(), 1., error_if_nonfinite=True)
            return torch.stack(values).sum(), {"decision": "apply", "gradient_norm": float(norm)}
        condition = controls(model)[style_index]
        if condition_space:
            condition = condition.detach().requires_grad_()
        regularization = .02 * condition.square().mean()
        if guarded_pitch:
            value, direction, decision = train_guarded_pitch(key, condition, regularization)
            value = value * scale
        else:
            loss, terms = evaluate_case(key, condition, training=True)
            value = scale * (loss + regularization)
            if not phrase_balance:
                value.backward()
                norm = nn.utils.clip_grad_norm_(controls.parameters(), 1., error_if_nonfinite=True)
                return value.detach(), {"decision": "apply", "gradient_norm": float(norm)}
            terms["native_loss"] = terms["native_loss"] + regularization
            direction, decision = balanced.objective_gradients(terms, condition, acoustic_phrase.AXIS_LOSSES)
        if direction is not None:
            gradient = torch.zeros_like(controls.residual)
            gradient[style_index] = direction * (scale * condition.numel() ** .5)
            controls.residual.grad = gradient
        return value.detach(), decision

    def train_batch(keys):
        style = links[keys[0]]["style"]
        style_index = by_style[style]
        scale = len(groups["train"]) / (len(styles) * weights[style])
        vectors, losses = [], []
        for key in keys:
            condition = controls(model)[style_index].detach().requires_grad_()
            loss, terms = evaluate_case(key, condition, training=True)
            regularization = .02 * condition.square().mean()
            terms["native_loss"] = terms["native_loss"] + regularization
            vectors.append(batch_descent.split_vectors(terms, condition, acoustic_phrase.AXIS_LOSSES))
            losses.append((scale * (loss + regularization)).detach())
        direction, decision = batch_descent.direction(vectors, batch_aggregation, pitch_guard=batch_pitch_guard)
        if direction is not None:
            gradient = torch.zeros_like(controls.residual)
            gradient[style_index] = direction * (len(keys) * scale * direction.numel() ** .5)
            controls.residual.grad = gradient
        return torch.stack(losses).mean(), decision

    def score_summary(metrics, count, *, pitch_optional=False):
        amount_error = metrics.pop("pitch_error_sum_st", None)
        material_error = metrics.pop("pitch_material_error_sum_st", None)
        near_movement = metrics.pop("pitch_near_movement_sum_st", None)
        phrase_errors = {name: metrics.pop(name) / count for name in acoustic_phrase.ERROR_FIELDS} if phrase_fit else {}
        report = {name: value / count if name.endswith("loss") or name == "cursor_error" else int(value)
                  for name, value in metrics.items()}
        report.update(phrase_errors)
        if pitch_targets:
            if amount_error is not None and metrics["pitch_contexts"]:
                report["pitch_mae_st"] = amount_error / metrics["pitch_contexts"]
            elif pitch_optional:
                report["pitch_contexts"] = 0
            else:
                raise ValueError("no registered validation contexts reached the frozen pitch estimator")
        if native_pitch:
            if not (metrics["pitch_material_contexts"] and metrics["pitch_near_contexts"]):
                raise ValueError("both material and near-target pitch contexts must reach the reserved optimizer check")
            report["pitch_material_mae_st"] = material_error / metrics["pitch_material_contexts"]
            report["pitch_near_mean_abs_shift_st"] = near_movement / metrics["pitch_near_contexts"]
        return report

    @torch.no_grad()
    def score_conditions(tables, *, subset=None, phase=None, validation_pass=None, validation_update=None,
                         allow_unmeasured_pitch=False, strength=1.):
        metrics = {name: Counter() for name in tables}
        pitch_optional = False
        if allow_unmeasured_pitch:
            if not subset or not set(subset) <= set(groups["train"]):
                raise ValueError("Only a scoped training comparison can report a missing pitch metric")
            pitch_optional = all(word_pitch_anchor(key) is None for key in subset)
        if subset is None:
            subset = groups["validation"]
        for index, key in enumerate(subset, 1):
            style = by_style[links[key]["style"]]
            for name, vectors in tables.items():
                loss, terms = evaluate_case(key, vectors[style] * strength, training=False, strength=strength)
                metrics[name].update({field: float(value) for field, value in terms.items()})
                metrics[name]["loss"] += float(loss)
            if phrase_fit and len(tables) == 1:
                print(json.dumps({"phase": "phrase-validation", "done": index, "total": len(subset), "key": key,
                                  "pass": validation_pass}), flush=True)
            if validation_update is not None:
                event = {"phase": "validation", "update": validation_update,
                         "done": index, "total": len(subset), "key": key}
                if guarded_pitch:
                    event.update(strength=strength,
                                 done=index + GUARDED_PITCH_STRENGTHS.index(strength) * len(subset),
                                 total=len(GUARDED_PITCH_STRENGTHS) * len(subset))
                print(json.dumps(event), flush=True)
            if phase:
                print(json.dumps({"phase": phase, "done": index, "total": len(subset), "key": key,
                                  "arms": len(tables)}), flush=True)
            elif len(tables) > 1:
                print(f"review {index}/{len(subset)} {key} scored {len(tables)} arms", flush=True)
        return {name: score_summary(values, len(subset), pitch_optional=pitch_optional) for name, values in metrics.items()}

    if phrase_waveform_guard:
        def prepare_transfer(keys):
            sources.update({key: load_example(rows[key], args.targets.parent) for key in keys})
            prepare_replay(keys)

        waveform_guard.run(args, audit, contract, guard_registration, styles, controls(model).detach(),
                           evaluate_case, prepare_transfer)
        return

    if args.checkpoint_review:
        from review_native_pitch_checkpoints import run as review_checkpoints

        review_checkpoints(args, contract, model, controls, score_conditions, training_keys=groups["train"])
        return

    @torch.no_grad()
    def score(validation_pass, update):
        tables = {"candidate": controls(model)}
        if graded:
            metrics = {strength: Counter() for strength in GRADED_STRENGTHS}
            keys = groups["validation"]
            for index, key in enumerate(keys, 1):
                style = by_style[links[key]["style"]]
                for strength in GRADED_STRENGTHS:
                    vector = affect_strength.apply_strength(tables["candidate"][style], strength, controls.curvature[style])
                    loss, terms = evaluate_case(key, vector, training=False, strength=strength)
                    metrics[strength].update({name: float(value) for name, value in terms.items()})
                    metrics[strength]["loss"] += float(loss)
                print(json.dumps({"phase": "validation", "update": update, "done": index, "total": len(keys), "key": key}),
                      flush=True)
            by_strength = {str(strength): score_summary(values, len(keys)) for strength, values in metrics.items()}
            return {**by_strength["1.0"], "graded_response": by_strength,
                    "loss": sum(values["loss"] for values in by_strength.values()) / len(by_strength)}
        if not guarded_pitch:
            return score_conditions(tables, validation_pass=validation_pass, validation_update=update)["candidate"]
        at_strength = {strength: score_conditions(tables, validation_update=update, strength=strength)["candidate"]
                       for strength in GUARDED_PITCH_STRENGTHS}
        guards = {str(strength): {key: metrics[key] for key in PITCH_REPLAY_GUARDS}
                  for strength, metrics in at_strength.items()}
        return {**at_strength[1.], "pitch_replay_guards": guards}

    if phrase_group_diagnostic:
        vectors_path = args.out / "native-component-gradients.safetensors" if args.phrase_group_components else None
        comparison = grouped.run(styles, rows, links, groups["train"], by_style, model, controls,
                                 evaluate_case, word_pitch_anchor, acoustic_phrase.AXIS_LOSSES, grouped_baseline,
                                 vectors_path, grouped_exclusions)
        _json(args.out / "phrase-group-diagnostic.json", {
            "scope": "Compare common descent across disjoint training groups at the original warm start",
            "contract": contract, "rows": comparison,
            "native_component_gradients_sha256": sha256(vectors_path) if vectors_path is not None else None,
            "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        })
        return

    if getattr(args, "phrase_gradient_diagnostic", False):
        registered = []
        for style in styles:
            cases = sorted((key for key in groups["train"] if links[key]["style"] == style),
                           key=lambda key: (rows[key]["pair"]["native_frames"] + rows[key]["pair"]["target_frames"], key))
            if len(cases) < 2:
                raise ValueError(f"Missing two training recordings for {style}")
            selected = set()
            for quartile in (len(cases) // 4, len(cases) * 3 // 4):
                neighbors = sorted(range(len(cases)), key=lambda index: (abs(index - quartile), index))
                remaining = [cases[index] for index in neighbors if cases[index] not in selected]
                key = next((case for case in remaining if word_pitch_anchor(case) is not None), remaining[0])
                selected.add(key)
                registered.append((style, key))
        diagnostic = []
        for index, (style, key) in enumerate(registered, 1):
            condition = controls(model)[by_style[style]].detach().requires_grad_()
            _, terms = evaluate_case(key, condition, training=True)
            diagnostic.append({"id": key, "style": style, **acoustic_phrase.gradient_relationships(terms, condition)})
            print(f"{index}/{len(registered)} {key} measured native phrase and pitch gradients", flush=True)
        _json(args.out / "phrase-gradient-diagnostic.json", {
            "scope": "Shared conditioning gradients at the frozen warm start on training scripts, with word pitch where measurable",
            "contract": contract, "cases": len(diagnostic), "rows": diagnostic,
            "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        })
        return

    if progress is None:
        if phrase_fit:
            def case_frames(key):
                pair = rows[key]["pair"]
                return pair["native_frames"] + pair["target_frames"]

            longest = max(groups["train"], key=case_frames)
            _, preflight = train_batch([longest]) if phrase_batch else train_case(longest)
            if not phrase_balance and preflight["gradient_norm"] <= 0:
                raise ValueError("The phrase optimizer preflight requires a real Talker parameter gradient")
            optimizer.zero_grad(set_to_none=True)
            longest_validation = max(groups["validation"], key=case_frames)
            with torch.no_grad():
                vector = controls(model)[by_style[links[longest_validation]["style"]]]
                loss, _ = evaluate_case(longest_validation, vector, training=False)
            if not torch.isfinite(loss):
                raise ValueError("The longest phrase validation case returned a non-finite loss")
            print(json.dumps({"phase": "phrase-preflight", "case": longest, **preflight,
                              "validation_case": longest_validation,
                              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}), flush=True)
        baseline = score("warm-start", 0)
        progress = {"epoch": 0, "step": 0, "baseline": baseline, "history": [], "best": None}
        save_training_state(checkpoint_path, contract, controls, optimizer, progress)
        print(json.dumps({"baseline": baseline}), flush=True)
    else:
        print(json.dumps({"resumed_epoch": progress["epoch"], "resumed_update": progress["step"]}), flush=True)
    by_epoch = len(groups["train"])
    start_epoch = progress["epoch"]
    for epoch in range(start_epoch, args.epochs):
        if phrase_batch:
            order = batch_descent.batches(groups["train"], links, rows, batch_width, args.seed + epoch)
        else:
            order = ([key] for key in Random(args.seed + epoch).sample(groups["train"], by_epoch))
        completed = progress["step"] if epoch == start_epoch else 0
        step = 0
        for keys in order:
            before = step
            step += len(keys)
            if step <= completed:
                continue
            if before < completed:
                raise ValueError("The resume checkpoint falls within a registered training batch")
            key = keys[0]
            optimizer.zero_grad(set_to_none=True)
            value, decision = train_batch(keys) if phrase_batch else train_case(key)
            if decision["decision"] == "apply":
                optimizer.step()
            if condition_space:
                counts = progress.setdefault("common_descent_decisions", {})
                outcome = decision["decision"]
                counts[outcome] = counts.get(outcome, 0) + 1
                phase = "native-pitch-common-descent" if guarded_pitch else "phrase-common-descent"
                if guarded_graded:
                    phase = "graded-lexical-common-descent"
                event = {"phase": phase, "step": epoch * by_epoch + step, "case": key, **decision}
                if phrase_batch:
                    event["batch_cases"] = keys
                print(json.dumps(event), flush=True)
            if step // args.checkpoint_every != before // args.checkpoint_every:
                progress.update(epoch=epoch, step=step)
                save_training_state(checkpoint_path, contract, controls, optimizer, progress)
            print(f"{epoch * by_epoch + step}/{args.epochs * by_epoch} {key} {value.item():.6f}", flush=True)
        observed = score("candidate", (epoch + 1) * by_epoch)
        progress["history"].append(observed)
        print(json.dumps({"epoch": epoch + 1, "metrics": observed}), flush=True)
        best = progress["best"]
        previous = best["metrics"] if best is not None else progress["baseline"]
        improves_pitch = not pitch_targets or observed["pitch_mae_st"] < previous["pitch_mae_st"]
        if native_pitch:
            improves_pitch = (improves_pitch and observed["pitch_material_mae_st"] < previous["pitch_material_mae_st"]
                              and observed["pitch_near_mean_abs_shift_st"] <= previous["pitch_near_mean_abs_shift_st"])
        if guarded_pitch:
            warm_guards = progress["baseline"]["pitch_replay_guards"]
            improves_pitch = improves_pitch and all(
                fields[key] <= warm_guards[strength][key]
                for strength, fields in observed["pitch_replay_guards"].items() for key in PITCH_REPLAY_GUARDS
            )
        improves_phrase = not phrase_fit or all(observed[name] < previous[name] for name in acoustic_phrase.ERROR_FIELDS)
        preserves_words = not graded or all(
            fields[key] <= progress["baseline"]["graded_response"][strength][key]
            for strength, fields in observed["graded_response"].items() for key in LEXICAL_GUARDS
        )
        if observed["loss"] < previous["loss"] and improves_pitch and improves_phrase and preserves_words:
            with torch.no_grad():
                states = controls(model).detach().cpu().contiguous()
            progress["best"] = {"epoch": epoch + 1, "metrics": observed, "states": states}
            if graded:
                progress["best"]["curvature"] = controls.curvature.detach().cpu().contiguous()
        progress.update(epoch=epoch + 1, step=0)
        save_training_state(checkpoint_path, contract, controls, optimizer, progress)
    best = progress["best"]
    accepted = None
    if best is not None:
        path = args.out / "conditions.safetensors"
        tensors = {"global_condition": best["states"]}
        if graded:
            tensors["strength_curvature"] = best["curvature"]
        _atomic(path, lambda file: file.write(save(tensors)))
        accepted = {"epoch": best["epoch"], "metrics": best["metrics"], "condition_sha256": sha256(path)}
        _json(args.out / "best.json", accepted)
    summary = {**contract, "baseline": progress["baseline"], "epochs": progress["history"], "best": accepted}
    if condition_space:
        summary["common_descent_decisions"] = progress["common_descent_decisions"]
    _json(args.out / "summary.json", summary)


def run(args):
    if not args.resume:
        args.out.mkdir(mode=0o700)
    with (args.out / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another worker is already writing this native delivery fit") from error
        fit(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "registration", "targets", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "registration-sha256", "targets-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--epochs", default=3, type=int)
    cli.add_argument("--checkpoint-every", default=30, type=int)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--native-replay", action="store_true")
    cli.add_argument("--lexical-replay", type=Path)
    cli.add_argument("--lexical-replay-sha256")
    cli.add_argument("--pitch-targets", type=Path)
    cli.add_argument("--pitch-targets-sha256")
    cli.add_argument("--native-pitch-trajectories", type=Path)
    cli.add_argument("--native-pitch-trajectories-sha256")
    cli.add_argument("--guarded-native-pitch", action="store_true",
                     help="Train emitted strength levels with common descent for pitch and lexical replay")
    cli.add_argument("--graded-latent-response", action="store_true",
                     help="Train a nonlinear graded condition with paired native latent targets and lexical replay")
    cli.add_argument("--guard-graded-lexical", action="store_true",
                     help="Require one condition-space update to improve all graded and lexical losses")
    cli.add_argument("--initial-fit", type=Path)
    cli.add_argument("--initial-fit-sha256")
    cli.add_argument("--inherit-strength-curve", action="store_true",
                     help="Initialize both the native condition and its curvature from a pinned graded fit")
    cli.add_argument("--phrase-fit", type=Path)
    cli.add_argument("--phrase-fit-sha256")
    cli.add_argument("--phrase-absolute-error", action="store_true",
                     help="Train on scaled absolute phrase and word pitch errors while keeping validation unchanged")
    cli.add_argument("--phrase-balance", type=Path)
    cli.add_argument("--phrase-balance-sha256")
    cli.add_argument("--phrase-group-diagnostic", type=Path)
    cli.add_argument("--phrase-group-diagnostic-sha256")
    cli.add_argument("--phrase-group-components", action="store_true")
    cli.add_argument("--phrase-waveform-guard", type=Path)
    cli.add_argument("--phrase-waveform-guard-sha256")
    cli.add_argument("--phrase-batch", type=Path)
    cli.add_argument("--phrase-batch-sha256")
    cli.add_argument("--phrase-gradient-diagnostic", action="store_true")
    cli.add_argument("--checkpoint-review", type=Path)
    cli.add_argument("--checkpoint-review-sha256")
    cli.add_argument("--seed", default=20261206, type=int)
    cli.add_argument("--rate", default=.0015, type=float)
    options = cli.parse_args()
    if not 1 <= options.epochs <= 12 or not 0 < options.rate <= .02 or options.checkpoint_every < 1:
        cli.error("invalid native delivery training budget")
    if bool(options.lexical_replay) != bool(options.lexical_replay_sha256) or options.lexical_replay and not options.native_replay:
        cli.error("lexical replay needs a pinned clock and the native replay arm")
    if bool(options.pitch_targets) != bool(options.pitch_targets_sha256) or options.pitch_targets and not options.lexical_replay:
        cli.error("word pitch supervision needs pinned targets and native lexical replay")
    if bool(options.native_pitch_trajectories) != bool(options.native_pitch_trajectories_sha256) or (
            options.native_pitch_trajectories and not options.pitch_targets):
        cli.error("native pitch trajectories require pinned word pitch supervision")
    if options.guarded_native_pitch and (not options.native_pitch_trajectories or options.checkpoint_review):
        cli.error("guarded native pitch requires emitted trajectories and a training run")
    if bool(options.phrase_fit) != bool(options.phrase_fit_sha256) or (
            options.phrase_fit and (options.native_pitch_trajectories or not options.pitch_targets)):
        cli.error("phrase training needs a pinned phrase registration and the original word pitch targets")
    if options.phrase_absolute_error and (not options.phrase_fit or options.checkpoint_review):
        cli.error("absolute-error supervision needs a phrase fit and applies only to training")
    if options.phrase_gradient_diagnostic and (not options.phrase_fit or options.resume or options.checkpoint_review):
        cli.error("phrase gradient diagnostics need a fresh directory and pinned phrase registration")
    if bool(options.phrase_group_diagnostic) != bool(options.phrase_group_diagnostic_sha256) or (
            options.phrase_group_diagnostic and (not options.phrase_fit or options.resume or
            options.phrase_gradient_diagnostic or options.phrase_balance or options.checkpoint_review)):
        cli.error("grouped phrase gradients require a fresh directory and pinned grouped registration")
    if options.phrase_group_components and not options.phrase_group_diagnostic:
        cli.error("native loss components require the registered grouped diagnostic")
    if bool(options.phrase_waveform_guard) != bool(options.phrase_waveform_guard_sha256) or (
            options.phrase_waveform_guard and (not options.phrase_fit or options.resume or options.phrase_balance or
            options.phrase_gradient_diagnostic or options.phrase_group_diagnostic or options.checkpoint_review)):
        cli.error("waveform guard needs a fresh fit with a pinned proposal and transfer registration")
    if bool(options.phrase_batch) != bool(options.phrase_batch_sha256) or (options.phrase_batch and not options.phrase_balance):
        cli.error("batched phrase training needs a pinned recipe and the original common-descent registration")
    if bool(options.phrase_balance) != bool(options.phrase_balance_sha256) or (
            options.phrase_balance and (not options.phrase_fit or options.phrase_gradient_diagnostic or options.checkpoint_review)):
        cli.error("common-descent training needs a pinned balanced registration and the original phrase fit")
    if options.graded_latent_response and (not options.lexical_replay or options.pitch_targets or options.checkpoint_review):
        cli.error("graded latent response requires native lexical replay and its own fitting run")
    if options.guard_graded_lexical and not options.graded_latent_response:
        cli.error("graded lexical common descent requires graded native latent response")
    if options.inherit_strength_curve and not (options.graded_latent_response and options.initial_fit):
        cli.error("strength curve inheritance requires a pinned graded fit and graded training")
    if bool(options.initial_fit) != bool(options.initial_fit_sha256) or bool(options.initial_fit) != bool(
            options.native_pitch_trajectories or options.phrase_fit or options.graded_latent_response):
        cli.error("native pitch trajectory and phrase training require a pinned initial fit")
    if bool(options.checkpoint_review) != bool(options.checkpoint_review_sha256) or (
            options.checkpoint_review and (not (options.native_pitch_trajectories or options.phrase_fit) or options.resume)):
        cli.error("checkpoint review needs a frozen native pitch or phrase registration and a fresh output directory")
    run(options)
