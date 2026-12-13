"""Compare shared low-rank Talker output updates with the frozen native worker."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import importlib
import json
import math
import os
from pathlib import Path
from random import Random
import re
import sys
from time import monotonic

import torch
from safetensors.torch import load_file, save
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fit_e2_speaker_probe import acoustic_summary, predict as predict_speaker
from fit_talker_code_targets import emit
from hift_reference_oracle import sha256, verify
from native_phone_loss import PHONE_LOSS_WEIGHT, PhoneTargets, emission_slots, load_phone_readout, read_phone_targets
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.decoder_alignment import _load_adapter
from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel
from training_suite.training.sophon_voice import supervisor
from training_suite.training.sophon_voice.talker import projection_frame_delta, teacher_forced_frames


CODEC_WEIGHT = {"latent": 0.0, "latent-and-codec": 0.1}
REHEARSAL_ARM = "latent-and-codec-rehearsal"
REHEARSAL_WEIGHT = .5
REHEARSAL_ACOUSTIC_WEIGHT = .1
NATIVE_CONDITIONING_WEIGHT = .1
ACOUSTIC_REHEARSAL_LOSSES = ("acoustics", "spectral")
OUTPUT_TENSOR = "out.weight"
FLOW_TENSOR = "fm.out.weight"


@dataclass(frozen=True)
class RehearsalFeedback:
    decode: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]]
    original: Tensor


@dataclass(frozen=True)
class NativeFrames:
    hidden: Tensor
    stock: Tensor
    fitted: Tensor
    flow_tail: Tensor | None = field(default=None, kw_only=True)
    feedback: RehearsalFeedback | None = field(default=None, kw_only=True)
    anchor_native: bool = field(default=False, kw_only=True)

    @property
    def baseline(self):
        return self.fitted if self.anchor_native else self.stock


@dataclass(frozen=True)
class Utterance(NativeFrames):
    labels: Tensor | None
    focus: Tensor | None = None
    native_conditioning: Tensor | None = None
    phones: PhoneTargets | None = None


def load_manifest(path: Path, expected: str) -> dict:
    verify(path, expected)
    return json.loads(path.read_bytes())


def split_rows(targets: dict, split: dict) -> dict[str, list]:
    rows = {row["pair"]["id"]: row for row in targets["rows"]}
    groups = {part: split["groups"][part] for part in ("train", "validation")}
    all_ids = groups["train"] + groups["validation"]
    if (targets["completed"] != len(all_ids) or len(set(all_ids)) != len(all_ids)
            or set(all_ids) != rows.keys() or targets["pairs_sha256"] != split["pairs_sha256"]
            or any(not group for group in groups.values())):
        raise ValueError("shared fit requires the complete registered training and validation cohorts")
    result = {part: [rows[identifier] for identifier in group] for part, group in groups.items()}
    train = {row["pair"]["speaker"] for row in result["train"]}
    validation = {row["pair"]["speaker"] for row in result["validation"]}
    if train & validation or any(row["pair"]["human_features_sha256"] != split["train_sources"][row["pair"]["id"]]
                                 for row in result["train"]):
        raise ValueError("shared fit speaker split or training source identity changed")
    return result


def verify_assets(model_dir: Path, audit: dict, *, talker_digest: str | None = None) -> None:
    for name, entry in audit["assets"].items():
        expected = entry["sha256"]
        if name == "voices/chelsie.safetensors":
            expected = audit["conditioning"]["sha256"]
        elif name == "talker220/model.safetensors" and talker_digest is not None:
            expected = talker_digest
        verify(model_dir / name, expected)


def base_loader_metadata(model_dir: Path) -> dict[str, str]:
    directory = model_dir / "base"
    files = {file.name: sha256(file) for file in sorted(directory.glob("*.json")) if file.is_file()}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("native Talker imports require the base loader metadata")
    return files


@torch.no_grad()
def decode_native(frames, clock, cursors, spec, compiler, model, tokenizer, *, text_memory=None, condition=None):
    ids = clock["token_ids"]
    device = frames.device
    context = clock["text_context_length"]
    if (frames.shape != (len(cursors), model.mu.numel()) or not frames.numel()
            or not torch.isfinite(frames).all() or not 0 <= clock["register"] < model.reg.num_embeddings
            or any(not 0 <= cursor < len(ids) for cursor in cursors)):
        raise ValueError("shared fit target does not match the native text and frame geometry")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if text_memory is None:
            text_memory, count, offset, condition = compiler.prep(
                model, tokenizer, [""], ["en"], [{"ids": ids}],
            )[0]
            if count != len(ids) or offset != context:
                raise ValueError("shared fit text conditioning differs from the captured native context")
        if text_memory.shape != (len(ids) + context, model.bos.numel()) or not torch.isfinite(text_memory).all():
            raise ValueError("prepared memory differs from the native text geometry")
        response = teacher_forced_frames(
            model, text_memory[None], torch.zeros((1, len(text_memory)), dtype=torch.bool, device=device),
            torch.tensor([context], device=device), frames[None],
            torch.ones((1, len(frames)), dtype=torch.bool, device=device),
            torch.tensor([cursors], device=device), torch.tensor([clock["register"]], device=device),
            spec.sinus(len(frames), model.bos.numel(), device), lookahead=spec.LA,
            condition=condition[None] if condition is not None else None,
        )
        hidden = response.hidden[0].float()
        base = model.fm.to_z(response.base_frames[0])
        stock = model.fm.sample(hidden, 0., base)
    return hidden, stock, base[:, model.fm.K:]


def native_hidden(frames, clock, cursors, spec, compiler, model, tokenizer, *, text_memory=None, condition=None):
    hidden, stock, _ = decode_native(frames, clock, cursors, spec, compiler, model, tokenizer,
                                     text_memory=text_memory, condition=condition)
    return hidden, stock


def encode_utterance(row, target_dir, spec, compiler, model, tokenizer, *, keep_flow_tail=False,
                     anchor_native=False) -> Utterance:
    pair = row["pair"]
    filename = row["fitted_file"]
    if filename != f"{pair['id']}.safetensors" or Path(filename).name != filename:
        raise ValueError("unexpected cached frame filename")
    fitted_path = target_dir / filename
    feature_path = Path(pair["human_features"])
    verify(fitted_path, row["fitted_sha256"])
    verify(feature_path, pair["human_features_sha256"])
    fitted = load_file(fitted_path, device="cuda")["frames"].float()
    features = load_file(feature_path, device="cuda")
    phones = read_phone_targets(features, pair["target_codes"]) if pair.get("phone_targets") else None
    labels = features["speech_token"].flatten().long() if phones is None else None
    clock = pair["text_alignment"]
    if (len(fitted) != pair["target_frames"] or
            (labels is not None and (labels.shape != (pair["target_codes"],) or not labels.numel()))):
        raise ValueError("fitted human frames and speech codes differ from their verified source")
    cursors = clock.get("training_target_cursors", clock["duration_aligned_cursors"])
    memory = {}
    if pair.get("compiled_text_file"):
        compiled = Path(pair["compiled_text_file"])
        verify(compiled, pair["compiled_text_sha256"])
        memory = load_file(compiled, device="cuda")
        if "text_memory" not in memory:
            raise ValueError("registered cue targets must contain the original compiled text memory")
    hidden, stock, base_tail = decode_native(fitted, clock, cursors, spec, compiler, model, tokenizer,
                                             text_memory=memory.get("text_memory"), condition=memory.get("text_condition"))
    flow_tail = base_tail.contiguous() if keep_flow_tail else None
    if phones is not None:
        if "focus_code_indices" in pair or pair.get("native_conditioning_target"):
            raise ValueError("An utterance needs one registered acoustic supervision method")
        if anchor_native and row["fitted_sha256"] != pair.get("compiled_text_sha256"):
            raise ValueError("Native anchoring needs the original captured frames and compiled text")
        return Utterance(hidden, stock, fitted, None, phones=phones, flow_tail=flow_tail, anchor_native=anchor_native)
    focus = None
    if "focus_code_indices" in pair:
        focus, focus_frames = focus_masks(pair["focus_code_indices"], len(labels), len(fitted), fitted.device)
        fitted = torch.where(focus_frames[:, None], fitted, stock)
    conditioning = None
    if pair.get("native_conditioning_target"):
        conditioning = features["mel_conditioning"]
        if focus is None or conditioning.shape != (80, 2 * len(labels)) or not conditioning.isfinite().all():
            raise ValueError("Native conditioning targets require the original two-row speech-code clock")
    return Utterance(hidden, stock, fitted, labels, focus, conditioning, flow_tail=flow_tail)


def focus_masks(indices, codes, frames, device):
    """Map verified human word codes onto their original Talker frame slots."""
    if (not isinstance(indices, list) or not 0 < len(indices) < codes
            or any(type(index) is not int for index in indices)
            or sorted(set(indices)) != indices or indices[0] < 0 or indices[-1] >= codes):
        raise ValueError("Focused pronunciation supervision needs distinct word and surrounding code positions")
    slots = torch.arange(frames * 4, device=device)
    code_frames = slots[slots % 26 != 25][:codes] // 4
    if len(code_frames) != codes:
        raise ValueError("Focused pronunciation positions exceed the native emission clock")
    focus = torch.zeros(codes, dtype=torch.bool, device=device)
    focus[indices] = True
    focus_frames = torch.zeros(frames, dtype=torch.bool, device=device)
    focus_frames[code_frames[focus]] = True
    return focus, focus_frames


def read_rehearsal_source(registration, audit, human_split):
    capture = Path(registration["capture"]).resolve(strict=True)
    manifest = load_manifest(capture / "summary.json", registration["summary_sha256"])
    source = load_manifest(capture / "source.json", registration["source_sha256"])
    rows = {row["id"]: row for row in manifest["rows"]}
    groups = {part: registration["groups"][part] for part in ("train", "validation")}
    if (not all(groups.values()) or len(rows) != manifest["completed"] or manifest["planned"] != manifest["completed"]
            or manifest["replay_exact"] != manifest["completed"]
            or source.get("arm", "stock") != "stock" or source["model"] != audit["model"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["upstream_commit"] != audit["source_revision"]):
        raise ValueError("rehearsal requires complete stock capture with the same baked voice and native source")
    combined = groups["train"] + groups["validation"]
    if (len(set(combined)) != len(combined) or set(combined) != rows.keys()
            or set(groups["train"]) & set(human_split["groups"]["validation"])):
        raise ValueError("rehearsal and human validation examples overlap, or rehearsal coverage is incomplete")
    neutral = "text_memory" not in source
    if neutral:
        for part, identifiers in groups.items():
            selected = set(identifiers)
            if [key for key in human_split["groups"][part] if key in selected] != identifiers:
                raise ValueError("neutral rehearsal must follow the original speaker split and sample order")
    return {"capture": capture, "neutral": neutral,
            "groups": {name: [rows[key] for key in ids] for name, ids in groups.items()}}


def read_rehearsal(path, expected, audit, human_split):
    registration = load_manifest(path, expected)
    if "sources" not in registration:
        return {"native": read_rehearsal_source(registration, audit, human_split)}
    entries = registration["sources"]
    names = [entry["name"] for entry in entries]
    if (len(names) < 2 or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[a-z0-9-]+", name) for name in names)):
        raise ValueError("mixed rehearsal needs distinct, named native capture pools")
    pools = {entry["name"]: read_rehearsal_source(
        load_manifest(path.parent / entry["registration"], entry["sha256"]), audit, human_split,
    ) for entry in entries}
    combined_ids = [row["id"] for pool in pools.values() for rows in pool["groups"].values() for row in rows]
    texts = {part: {" ".join(MARKUP.sub("", row["tagged_text"]).casefold().split())
                    for pool in pools.values() for row in pool["groups"][part]}
             for part in ("train", "validation")}
    if len(set(combined_ids)) != len(combined_ids) or texts["train"] & texts["validation"]:
        raise ValueError("mixed rehearsal has duplicate capture IDs or shared training and validation texts")
    return pools


@torch.no_grad()
def encode_rehearsal(rows, capture, neutral, spec, compiler, model, tokenizer, *, keep_flow_tail=False,
                     frame_feedback=False, anchor_native=False):
    examples = []
    for row in rows:
        identifier = row["id"]
        if Path(identifier).name != identifier or row["language"] != "en" or not row["native_replay_exact"]:
            raise ValueError("invalid rehearsal capture row")
        path = capture / f"{identifier}.safetensors"
        verify(path, row["latent_sha256"])
        data = load_file(path, device="cuda")
        frames = data["frames"].float()
        clock = row["text_alignment"]
        memory = data.get("text_memory")
        if memory is None and (not neutral or any(mark in row["tagged_text"] for mark in "[<>]")):
            raise ValueError("tagged rehearsal requires the captured native text memory")
        decode = partial(
            decode_native, clock=clock, cursors=clock["pre_step_cursors"], spec=spec, compiler=compiler,
            model=model, tokenizer=tokenizer, text_memory=memory, condition=data.get("text_condition"),
        )
        hidden, stock, base_tail = decode(frames)
        flow_tail = base_tail.contiguous() if keep_flow_tail else None
        feedback = None
        if frame_feedback:
            _, original, _ = decode(frames if anchor_native else stock)
            feedback = RehearsalFeedback(decode, original)
        examples.append(NativeFrames(hidden, stock, frames, flow_tail=flow_tail, feedback=feedback,
                                     anchor_native=anchor_native))
    return examples


@torch.no_grad()
def label_rehearsal(rows, adapter):
    from prepare_talker_codec_alignment import emitted_codes

    result = []
    for row in rows:
        frames = row.fitted
        codes = emit(adapter, frames, emitted_codes(len(frames)))[0].argmax(dim=-1)
        result.append(Utterance(row.hidden, row.stock, frames, codes, flow_tail=row.flow_tail, feedback=row.feedback,
                                anchor_native=row.anchor_native))
    return result


class Projection(nn.Module):
    def __init__(self, width: int, channels: int, rank: int):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.up(self.down(hidden))

    def merged_delta(self):
        return self.up.weight @ self.down.weight


class FlowProjection(Projection):
    def __init__(self, flow, steps, rank):
        super().__init__(flow.out.in_features, flow.out.out_features, rank)
        # The optimizer and checkpoint contain only the projection parameters.
        object.__setattr__(self, "flow", flow)
        self.steps = steps

    def forward(self, utterance):
        flow = self.flow
        hidden = utterance.hidden
        if utterance.flow_tail is None:
            raise ValueError("Native flow training requires the original retained coordinates")
        base = flow.out.weight
        weight = (base.float() + self.merged_delta()).to(base.dtype)
        state = hidden.new_zeros((len(hidden), flow.K))

        def velocity(point, time, merged_weight):
            return torch.func.functional_call(flow, {"out.weight": merged_weight}, (point, time, hidden))

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            for step in range(self.steps):
                time = hidden.new_full((len(hidden),), step / self.steps)
                update = (checkpoint(velocity, state, time, weight, use_reentrant=False)
                          if torch.is_grad_enabled() else velocity(state, time, weight))
                state = state + update.float() / self.steps
            return flow.from_z(torch.cat((state, utterance.flow_tail.float()), dim=-1)).float()


def predict(projection, utterance, scale, tail):
    if projection is None:
        return utterance.baseline
    if isinstance(projection, FlowProjection):
        predicted = projection(utterance)
        if utterance.anchor_native:
            # The update is measured in the training replay. Apply it to the
            # original streaming frames so the fit does not learn a replay error.
            return utterance.fitted + (predicted - utterance.stock)
        return predicted
    return utterance.stock + projection_frame_delta(projection(utterance.hidden), scale, tail)


def focused_codec_terms(adapter, logits, utterance):
    focus = utterance.focus
    with torch.no_grad():
        stock = emit(adapter, utterance.stock, len(utterance.labels))[0][~focus]
    target = F.cross_entropy(logits[focus], utterance.labels[focus])
    outside = F.kl_div(logits[~focus].float().log_softmax(-1), stock.float().log_softmax(-1),
                       reduction="batchmean", log_target=True)
    return target, outside


def focused_conditioning_loss(predicted, target, focus):
    inside = focus.repeat_interleave(2)
    losses = []
    for region in (inside, ~inside):
        desired = target[:, region].float()
        scale = desired.square().mean().sqrt().clamp_min(.1)
        losses.append(F.smooth_l1_loss(predicted[:, region].float() / scale, desired / scale))
    return sum(losses)


@torch.no_grad()
def evaluate(projection, utterances, adapter, scale, tail, *, human_latent_weight=1.):
    residual = lexical = selection_codec = 0.
    focus_nll = outside_native_kl = 0.
    codes = exact = focus_exact = focus_codes = outside_codes = 0
    for utterance in utterances:
        predicted = predict(projection, utterance, scale, tail)
        residual += F.smooth_l1_loss(predicted / scale, utterance.fitted / scale).item()
        logits = emit(adapter, predicted, len(utterance.labels))[0]
        size = len(utterance.labels)
        cross_entropy = F.cross_entropy(logits, utterance.labels, reduction="sum").item()
        lexical += cross_entropy
        correct = logits.argmax(-1) == utterance.labels
        exact += int(correct.sum())
        codes += size
        if utterance.focus is None:
            selection_codec += cross_entropy
        else:
            focus_count = int(utterance.focus.sum())
            target, outside = focused_codec_terms(adapter, logits, utterance)
            selection_codec += size * float(target + outside)
            focus_codes += focus_count
            outside_codes += size - focus_count
            focus_exact += int(correct[utterance.focus].sum())
            focus_nll += focus_count * float(target)
            outside_native_kl += (size - focus_count) * float(outside)
    latent = residual / len(utterances)
    cross_entropy = lexical / codes
    metrics = {"latent_huber": latent, "codec_cross_entropy": cross_entropy, "exact_codes": exact, "codes": codes,
               "selection_loss": human_latent_weight * latent + .1 * (selection_codec / codes),
               "utterances": len(utterances)}
    if focus_codes:
        metrics.update(focus_codes=focus_codes, focus_exact_codes=focus_exact, focus_cross_entropy=focus_nll / focus_codes,
                       outside_codes=outside_codes, outside_native_kl=outside_native_kl / outside_codes)
    return metrics


def evaluate_rehearsal(projection, pools, adapter, scale, tail):
    by_pool = {name: evaluate(projection, groups["validation"], adapter, scale, tail) for name, groups in pools.items()}
    utterances = sum(row["utterances"] for row in by_pool.values())
    codes = sum(row["codes"] for row in by_pool.values())
    latent = sum(row["latent_huber"] * row["utterances"] for row in by_pool.values()) / utterances
    codec = sum(row["codec_cross_entropy"] * row["codes"] for row in by_pool.values()) / codes
    score = {"latent_huber": latent, "codec_cross_entropy": codec, "exact_codes": sum(row["exact_codes"] for row in by_pool.values()),
             "codes": codes, "utterances": utterances, "selection_loss": latent + .1 * codec}
    if len(by_pool) > 1:
        score["pools"] = by_pool
    return score


def replay_schedule(counts, steps, seed):
    """Cycle sources evenly and shuffle each pool only after consuming it."""
    order = []
    pools = list(counts)
    cycles = {name: [] for name in pools}
    served = dict.fromkeys(pools, 0)
    for step in range(steps):
        number = step % len(pools)
        name = pools[number]
        cursor = served[name] % counts[name]
        if cursor == 0:
            cycle = list(range(counts[name]))
            Random(seed + served[name] // counts[name] + number * 1009).shuffle(cycle)
            cycles[name] = cycle
        order.append((name, cycles[name][cursor]))
        served[name] += 1
    return order


def rehearsal_objective(adapter, prediction, reference, labels, scale, *, mode, acoustic_weight, speaker_probe):
    preserve = F.smooth_l1_loss(prediction / scale, reference / scale)
    logits, mel_condition, residual = emit(adapter, prediction, len(labels))
    if mode != "codes":
        # The native output remains the target distribution, including uncertain codec positions.
        with torch.no_grad():
            target_logits, target_mel, target_residual = emit(adapter, reference, len(labels))
        codec = F.kl_div(logits.float().log_softmax(dim=-1), target_logits.float().log_softmax(dim=-1),
                         reduction="batchmean", log_target=True)
    else:
        codec = F.cross_entropy(logits, labels)
    preserve += CODEC_WEIGHT["latent-and-codec"] * codec
    if mode in ACOUSTIC_REHEARSAL_LOSSES:
        for value, target in ((mel_condition, target_mel), (residual, target_residual)):
            target = target.float()
            level = target.square().mean().sqrt().clamp_min(.1)
            preserve += acoustic_weight * F.smooth_l1_loss(value.float() / level, target / level)
    if mode == "spectral":
        observed = acoustic_summary(mel_condition.T[None].float()).reshape(3, -1)
        expected = acoustic_summary(target_mel.T[None].float()).reshape_as(observed)
        summary_level = expected.square().mean(dim=1, keepdim=True).sqrt().clamp_min(.1)
        preserve += acoustic_weight * F.smooth_l1_loss(observed / summary_level,
                                                                 expected / summary_level)
    if speaker_probe is not None:
        with torch.no_grad():
            target_identity = predict_speaker(target_mel.T[None].float(), speaker_probe)
        identity = predict_speaker(mel_condition.T[None].float(), speaker_probe)
        preserve += .25 * (1. - F.cosine_similarity(identity, target_identity).mean())
    return preserve


def update_projection(projection, optimizer, utterance, adapter, scale, tail, *, codec_weight, replay=None,
                      rehearsal_weight=REHEARSAL_WEIGHT, rehearsal_loss="codes", human_latent_weight=1.,
                      rehearsal_acoustic_weight=REHEARSAL_ACOUSTIC_WEIGHT, speaker_probe=None, phone_readout=None):
    optimizer.zero_grad(set_to_none=True)
    predicted = predict(projection, utterance, scale, tail)
    regularization = .02 * ((predicted - utterance.baseline) / scale).square().mean()
    phone_loss = None
    if utterance.phones is not None:
        targets = utterance.phones
        slots = emission_slots(len(predicted), targets.code_count, predicted.device)
        retained_frames = torch.ones(len(predicted), dtype=torch.bool, device=predicted.device)
        retained_frames[slots[targets.positions] // 4] = False
        residual = F.smooth_l1_loss(predicted / scale, utterance.fitted / scale, reduction="none").mean(dim=1)
        loss = human_latent_weight * (residual * retained_frames).sum() / retained_frames.sum().clamp_min(1) + regularization
        phone_loss = phone_readout(predicted, targets, slots)
        loss += PHONE_LOSS_WEIGHT * phone_loss
        if codec_weight:
            retain = torch.ones(targets.code_count, dtype=torch.bool, device=predicted.device)
            retain[targets.positions] = False
            logits = emit(adapter, predicted, targets.code_count)[0][retain]
            with torch.no_grad():
                stock_logits = emit(adapter, utterance.fitted, targets.code_count)[0][retain]
            loss += codec_weight * F.kl_div(logits.float().log_softmax(-1), stock_logits.float().log_softmax(-1),
                                            reduction="batchmean", log_target=True)
    else:
        loss = human_latent_weight * F.smooth_l1_loss(predicted / scale, utterance.fitted / scale) + regularization
        if codec_weight or utterance.native_conditioning is not None:
            logits, conditioning, _ = emit(adapter, predicted, len(utterance.labels))
        if codec_weight:
            terms = (F.cross_entropy(logits, utterance.labels) if utterance.focus is None
                     else sum(focused_codec_terms(adapter, logits, utterance)))
            loss += codec_weight * terms
        if utterance.native_conditioning is not None:
            loss += NATIVE_CONDITIONING_WEIGHT * focused_conditioning_loss(
                conditioning, utterance.native_conditioning, utterance.focus)
    loss.backward()
    if replay is not None:
        prediction = predict(projection, replay, scale, tail)
        weight = rehearsal_weight if replay.feedback is None else rehearsal_weight / 2
        settings = {"mode": rehearsal_loss, "acoustic_weight": rehearsal_acoustic_weight, "speaker_probe": speaker_probe}
        preserve = rehearsal_objective(adapter, prediction, replay.fitted, replay.labels, scale, **settings)
        (weight * preserve).backward()
        if replay.feedback is not None:
            # Refresh the previous-frame inputs once on the registered text clock.
            hidden, stock, flow_tail = replay.feedback.decode(prediction.detach())
            original = replay.feedback.original
            feedback = NativeFrames(hidden, stock, original, flow_tail=flow_tail)
            preserve = rehearsal_objective(adapter, predict(projection, feedback, scale, tail),
                                           original, replay.labels, scale, **settings)
            (weight * preserve).backward()
    torch.nn.utils.clip_grad_norm_(projection.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return None if phone_loss is None else float(phone_loss.detach())


@torch.no_grad()
def measure_training_phones(projection, utterances, phone_readout, scale, tail):
    losses = []
    for utterance in utterances:
        if utterance.phones is not None:
            frames = predict(projection, utterance, scale, tail)
            slots = emission_slots(len(frames), utterance.phones.code_count, frames.device)
            losses.append(float(phone_readout(frames, utterance.phones, slots)))
    return losses


def fit_arm(name, args, dimensions, datasets, adapter, scale, tail, rehearsal=None, *, speaker_probe=None,
            phone_readout=None, flow=None, flow_steps=None):
    torch.manual_seed(args.seed)
    projection = (Projection(*dimensions, args.rank) if flow is None
                  else FlowProjection(flow, flow_steps, args.rank)).cuda()
    if flow is not None:
        examples = [datasets["validation"][0]]
        if getattr(args, "anchor_native_frames", False):
            anchored = next((row for row in datasets["train"] if row.anchor_native), None)
            if anchored is not None:
                examples.append(anchored)
            examples.extend(pool["validation"][0] for pool in (rehearsal or {}).values())
        with torch.no_grad():
            error = max((predict(projection, example, scale, tail) - example.baseline).abs().max().item()
                        for example in examples)
        if not math.isfinite(error) or error > 1e-5:
            raise ValueError(f"Zero flow update differs from the original native trajectory by {error}")
        print(json.dumps({"flow_forward_max_error": error}), flush=True)
    if args.rehearsal_frame_feedback:
        replay = next(iter(rehearsal.values()))["train"][0]
        with torch.no_grad():
            prediction = predict(projection, replay, scale, tail)
            hidden, stock, flow_tail = replay.feedback.decode(prediction)
            original = replay.feedback.original
            refreshed = NativeFrames(hidden, stock, original, flow_tail=flow_tail)
            error = (predict(projection, refreshed, scale, tail) - original).abs().max().item()
        if not math.isfinite(error) or error > 1e-5:
            raise ValueError(f"Zero flow update differs from the original refreshed trajectory by {error}")
        print(json.dumps({"feedback_forward_max_error": error}), flush=True)
    initial_phones = (measure_training_phones(None, datasets["train"], phone_readout, scale, tail)
                      if flow is not None and phone_readout is not None else [])
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.rate)
    path = args.out / f"{name}.pt"
    epochs = []
    best = None
    if args.resume and path.is_file():
        state = torch.load(path, map_location="cuda", weights_only=True)
        projection.load_state_dict(state["projection"])
        optimizer.load_state_dict(state["optimizer"])
        epochs, best = state["epochs"], state["best"]
    replay_order = []
    if name == REHEARSAL_ARM:
        counts = {name: len(groups["train"]) for name, groups in rehearsal.items()}
        replay_order = replay_schedule(counts, args.epochs * len(datasets["train"]), args.seed + args.epochs)
    for epoch in range(len(epochs), args.epochs):
        indices = list(range(len(datasets["train"])))
        Random(args.seed + epoch).shuffle(indices)
        phone_losses = []
        for step, index in enumerate(indices):
            replay = None
            replay_weight = args.rehearsal_weight
            replay_probe = None
            if name == REHEARSAL_ARM:
                pool, slot = replay_order[epoch * len(indices) + step]
                replay = rehearsal[pool]["train"][slot]
                replay_weight *= args.rehearsal_pool_weights.get(pool, 1.)
                if args.rehearsal_speaker_probe_pool in (None, pool):
                    replay_probe = speaker_probe
            phone_loss = update_projection(projection, optimizer, datasets["train"][index], adapter, scale, tail,
                              codec_weight=CODEC_WEIGHT.get(name, CODEC_WEIGHT["latent-and-codec"]), replay=replay,
                              rehearsal_weight=replay_weight, rehearsal_loss=args.rehearsal_loss,
                              human_latent_weight=args.human_latent_weight,
                              rehearsal_acoustic_weight=args.rehearsal_acoustic_weight, speaker_probe=replay_probe,
                              phone_readout=phone_readout)
            if phone_loss is not None:
                phone_losses.append(phone_loss)
            if phone_readout is not None:
                print(json.dumps({"phase": "phone-assisted-fit", "done": epoch * len(indices) + step + 1,
                                  "total": args.epochs * len(indices), "phone_loss": phone_loss}), flush=True)
        score = evaluate(projection, datasets["validation"], adapter, scale, tail,
                         human_latent_weight=args.human_latent_weight)
        if rehearsal:
            score["rehearsal_validation"] = evaluate_rehearsal(projection, rehearsal, adapter, scale, tail)
        if phone_losses:
            score["phone_supervision"] = {"utterances": len(phone_losses), "mean_loss": sum(phone_losses) / len(phone_losses)}
        if initial_phones:
            final_phones = measure_training_phones(projection, datasets["train"], phone_readout, scale, tail)
            score["training_phone_comparison"] = {
                "utterances": len(final_phones), "stock_loss": sum(initial_phones) / len(initial_phones),
                "candidate_loss": sum(final_phones) / len(final_phones),
                "improved_utterances": sum(after < before for before, after in zip(initial_phones, final_phones, strict=True)),
            }
        epochs.append({"epoch": epoch + 1, **score})
        if best is None or score["selection_loss"] < best["score"]["selection_loss"]:
            best = {"score": epochs[-1], "delta": projection.merged_delta().detach().cpu()}
        state = {"projection": projection.state_dict(), "optimizer": optimizer.state_dict(),
                 "epochs": epochs, "best": best}
        _atomic(path, lambda stream, saved=state: torch.save(saved, stream))
        print(json.dumps({"arm": name, **epochs[-1]}), flush=True)
    candidate = args.out / f"{name}.safetensors"
    if not torch.isfinite(best["delta"]).all() or not torch.count_nonzero(best["delta"]):
        raise RuntimeError(f"{name} projection is empty or nonfinite")
    tensor = OUTPUT_TENSOR if flow is None else FLOW_TENSOR
    _atomic(candidate, lambda stream: stream.write(save({f"{tensor}.delta": best["delta"].cpu().contiguous()})))
    return {"candidate": candidate.name, "sha256": sha256(candidate), "selected": best["score"], "epochs": epochs,
            "rehearsal_updates": {name: sum(pool == name for pool, _ in replay_order) for name in (rehearsal or ())}}


def admitted_shared_fit(args):
    ticket = Path(os.environ["SOPHON_VOICE_ADMISSION"])
    admission_pin = supervisor.artifact_ref(ticket)
    admission = supervisor._read(ticket)
    plan = supervisor._read(supervisor._verify(admission["plan"]))
    recipe = supervisor._read(supervisor._verify(plan["inputs"]["recipe"]))
    phases = recipe["updates_per_segment"]
    if not (admission["schema"] == supervisor.SCHEMA and admission["kind"] == "admission"
            and admission["gpu_uuids"] == [args.gpu] and admission["vram_mib"] == args.memory_mib
            and plan["inputs"]["model"] == supervisor.artifact_ref(args.audit)
            and plan["inputs"]["dataset"] == supervisor.artifact_ref(args.split)
            and plan["inputs"]["targets"] == supervisor.artifact_ref(args.targets)
            and recipe["arm"] == args.supervised_arm and recipe["learning_rate"] == args.rate
            and recipe["rank"] == args.rank and recipe.get("rehearsal_sha256") == args.rehearsal_sha256
            and recipe.get("rehearsal_weight", REHEARSAL_WEIGHT) == args.rehearsal_weight
            and recipe.get("rehearsal_loss", "codes") == args.rehearsal_loss
            and recipe.get("rehearsal_acoustic_weight", REHEARSAL_ACOUSTIC_WEIGHT) == args.rehearsal_acoustic_weight
            and recipe.get("rehearsal_pool_weights", {}) == args.rehearsal_pool_weights
            and recipe.get("rehearsal_speaker_probe_sha256") == args.rehearsal_speaker_probe_sha256
            and recipe.get("rehearsal_speaker_probe_pool") == args.rehearsal_speaker_probe_pool
            and recipe.get("human_latent_weight", 1.) == args.human_latent_weight):
        raise ValueError("Talker arguments do not match the supervised native recipe")
    if args.resume or (args.supervised_arm == REHEARSAL_ARM) != bool(args.rehearsal):
        raise ValueError("supervised resume and replay use the registered checkpoint and recipe")
    args.seed = plan["seed"]
    args.out = Path(admission["output"])
    if args.out != Path(os.environ["SOPHON_VOICE_SEGMENT_OUT"]):
        raise ValueError("Talker output differs from the admitted segment")
    updates = supervisor._count(phases[admission["phase"]], "updates_per_segment", minimum=1)
    return admission_pin, admission, updates


def fit_supervised(args, scope, started, dimensions, datasets, adapter, scale, tail, replay, *, speaker_probe=None,
                   phone_readout=None):
    admission_pin, admission, updates = scope
    recipe_digest = supervisor._read(supervisor._verify(admission["plan"]))["inputs"]["recipe"]["sha256"]
    torch.manual_seed(args.seed)
    projection = Projection(*dimensions, args.rank).cuda()
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    step = 0
    if admission["resume"] is not None:
        previous = supervisor.SegmentSupervisor._checkpoint(admission["resume"], file_contents=True)
        saved = torch.load(previous["files"]["trainer_state"]["path"], map_location="cpu", weights_only=True)
        if saved["step"] != previous["step"] or saved["seed"] != args.seed or saved["contract"] != recipe_digest:
            raise ValueError("optimizer resume differs from the registered recipe or seed")
        projection.load_state_dict(saved["projection"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        step = saved["step"]
    elapsed = 0
    checkpoints = []
    last_step = step
    original_step = step
    train = datasets["train"]
    counts = {name: len(groups["train"]) for name, groups in (replay or {}).items()}
    replay_names = tuple(sorted(counts))
    replay_orders = {}
    train_epoch = -1
    finish_by = admission["elapsed_seconds"] - min(120, max(2, admission["elapsed_seconds"] // 10))

    def record(seconds):
        delta = projection.merged_delta().detach().cpu().contiguous()
        if not torch.isfinite(delta).all() or not torch.count_nonzero(delta):
            raise RuntimeError("supervised Talker update is empty or nonfinite")
        weights = args.out / f"step-{step:09d}.safetensors"
        state = args.out / f"step-{step:09d}.pt"
        _atomic(weights, lambda stream: stream.write(save({"out.weight.delta": delta})))
        _atomic(state, lambda stream: torch.save({
            "projection": projection.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(), "step": step, "seed": args.seed, "contract": recipe_digest,
        }, stream))
        manifest = args.out / f"step-{step:09d}.json"
        supervisor._write_once(manifest, {
            "schema": supervisor.SCHEMA, "kind": "checkpoint", "admission_sha256": admission_pin["sha256"],
            "step": step, "elapsed_seconds": seconds, "state_has": sorted(supervisor.CHECKPOINT_STATE),
            "files": {"weights": supervisor.artifact_ref(weights), "trainer_state": supervisor.artifact_ref(state)},
        })
        checkpoints.append(supervisor.artifact_ref(manifest))

    while step < original_step + updates:
        epoch, cursor = divmod(step, len(train))
        if train_epoch != epoch:
            order = list(range(len(train)))
            Random(args.seed + epoch).shuffle(order)
            train_epoch = epoch
        example = None
        replay_weight = args.rehearsal_weight
        replay_probe = None
        if replay_names:
            pool_index = step % len(replay_names)
            name = replay_names[pool_index]
            turn, slot = divmod(step // len(replay_names), counts[name])
            last_turn, order_replay = replay_orders.get(name, (-1, []))
            if last_turn != turn:
                order_replay = list(range(counts[name]))
                Random(args.seed + pool_index * 1009 + turn).shuffle(order_replay)
                replay_orders[name] = turn, order_replay
            example = replay[name]["train"][order_replay[slot]]
            replay_weight *= args.rehearsal_pool_weights.get(name, 1.)
            if args.rehearsal_speaker_probe_pool in (None, name):
                replay_probe = speaker_probe
        weight = CODEC_WEIGHT.get(args.supervised_arm, CODEC_WEIGHT["latent-and-codec"])
        update_projection(projection, optimizer, train[order[cursor]], adapter, scale, tail,
                          codec_weight=weight, replay=example, rehearsal_weight=replay_weight,
                          rehearsal_loss=args.rehearsal_loss, human_latent_weight=args.human_latent_weight,
                          rehearsal_acoustic_weight=args.rehearsal_acoustic_weight, speaker_probe=replay_probe,
                          phone_readout=phone_readout)
        scheduler.step()
        step += 1
        seconds = max(1, math.ceil(monotonic() - started))
        # Leave time for writing the checkpoint before the outer broker deadline.
        finish = step == original_step + updates or seconds >= finish_by
        if (finish or step - last_step >= admission["checkpoint_every_updates"]
                or seconds - elapsed >= supervisor.CHECKPOINT_SECONDS - 60):
            record(seconds)
            elapsed, last_step = seconds, step
            _json(args.out / "progress.json", {
                "schema": supervisor.SCHEMA, "kind": "training", "admission_sha256": admission_pin["sha256"],
                "resumed_from": admission["resume"], "elapsed_seconds": elapsed, "step": step,
                "checkpoints": checkpoints,
            })
        if finish:
            break
    report = supervisor._read(args.out / "progress.json")
    supervisor._write_once(args.out / "training.json", report)


def load_rehearsal_speaker_probe(summary_path, expected, rehearsal_sha256):
    probe = load_manifest(summary_path, expected)
    if probe["rehearsal_sha256"] != rehearsal_sha256 or probe["validation_cases"] < 1:
        raise ValueError("speaker probe requires the registered native rehearsal and its held-out validation")
    weights = summary_path.with_name("probe.safetensors")
    verify(weights, probe["checkpoint_sha256"])
    values = load_file(weights, device="cuda")
    shapes = {"mean": (240,), "scale": (240,), "readout": (240, 192), "bias": (192,)}
    if (values.keys() != shapes.keys()
            or any(tensor.shape != shapes[name] or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
                   for name, tensor in values.items()) or (values["scale"] <= 0).any()):
        raise ValueError("invalid native rehearsal speaker probe tensors")
    return values


def train(args):
    started = monotonic()
    scope = admitted_shared_fit(args) if args.supervised_arm else None
    audit = load_manifest(args.audit, args.audit_sha256)
    split = load_manifest(args.split, args.split_sha256)
    targets = load_manifest(args.targets, args.targets_sha256)
    if targets["audit_sha256"] != args.audit_sha256:
        raise ValueError("shared target weights do not match their original audit")
    groups = split_rows(targets, split)
    phone_spec = targets.get("phone_supervision")
    contrast_spec = targets.get("phone_contrast")
    phone_count = sum(bool(row["pair"].get("phone_targets")) for row in groups["train"])
    if (bool(phone_count) != bool(phone_spec)
            or any(row["pair"].get("phone_targets") for row in groups["validation"])):
        raise ValueError("The auxiliary phone targets require a registered training-only readout")
    if args.anchor_native_frames and not (phone_count or args.rehearsal):
        raise ValueError("Native frame anchoring needs original-clock phone supervision or native rehearsal")
    rehearsal_sources = read_rehearsal(args.rehearsal, args.rehearsal_sha256, audit, split) if args.rehearsal else None
    if args.rehearsal_pool_weights.keys() - (rehearsal_sources or {}).keys():
        raise ValueError("pool weights must refer to registered rehearsal pools")
    if args.rehearsal_speaker_probe_pool and args.rehearsal_speaker_probe_pool not in (rehearsal_sources or {}):
        raise ValueError("speaker probe pool must be registered for rehearsal")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-")
            or torch.cuda.device_count() != 1):
        raise RuntimeError("the shared fit requires its exact broker-scoped GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("invalid shared fit CUDA budget")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(args.seed)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native Talker source differs from its immutable audit")
    verify_assets(args.model_dir, audit)
    sources = args.upstream / "sophon_expressive"
    sys.path.insert(0, str(sources))
    spec = importlib.import_module("talker220_model")
    compiler = importlib.import_module("talker220_engine")
    if any(Path(module.__file__).resolve().parent != sources.resolve() for module in (spec, compiler)):
        raise ValueError("Talker module imported outside of its pinned checkout")
    model, tokenizer = spec.load(str(args.model_dir), "cuda")
    model.eval().requires_grad_(False)
    flow = model.fm if args.native_flow else None
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    contract = {"scope": "speaker-disjoint shared Talker output projection under teacher forcing",
                "audit_sha256": args.audit_sha256, "targets_sha256": args.targets_sha256, "split_sha256": args.split_sha256,
                "script_sha256": sha256(Path(__file__)), "base_talker_sha256": audit["assets"]["talker220/model.safetensors"]["sha256"],
                "voice_sha256": audit["conditioning"]["sha256"], "rank": args.rank,
                "epochs": args.epochs, "learning_rate": args.rate, "seed": args.seed,
                "human_latent_weight": args.human_latent_weight}
    if flow is not None:
        contract.update(scope="speaker-disjoint shared Talker flow output projection under teacher forcing",
                        changed_tensor=FLOW_TENSOR, flow_steps=spec.FNSTEP)
    if args.anchor_native_frames:
        contract["flow_baseline"] = "captured_stream_frames_plus_eager_flow_delta"
    conditioning_targets = sum(bool(row["pair"].get("native_conditioning_target")) for row in targets["rows"])
    if conditioning_targets:
        contract.update(native_conditioning_targets=conditioning_targets,
                        native_conditioning_weight=NATIVE_CONDITIONING_WEIGHT)
    if phone_spec:
        contract.update(phone_training_targets=phone_count, phone_readout_sha256=phone_spec["weights"]["sha256"],
                        phone_loss_weight=PHONE_LOSS_WEIGHT)
    if contrast_spec is not None:
        contract["phone_contrast"] = contrast_spec
    if rehearsal_sources:
        contract.update(rehearsal_sha256=args.rehearsal_sha256, rehearsal_weight=args.rehearsal_weight,
                        rehearsal_loss=args.rehearsal_loss,
                        rehearsal_pools={name: {part: len(rows) for part, rows in pool["groups"].items()}
                                         for name, pool in rehearsal_sources.items()})
        if args.rehearsal_frame_feedback:
            contract["rehearsal_frame_feedback"] = "one_refresh_at_registered_text_cursor"
        if args.rehearsal_pool_weights:
            contract["rehearsal_pool_weights"] = args.rehearsal_pool_weights
        if args.rehearsal_loss in ACOUSTIC_REHEARSAL_LOSSES:
            contract["rehearsal_acoustic_weight"] = args.rehearsal_acoustic_weight
        if args.rehearsal_speaker_probe:
            contract["rehearsal_speaker_probe_sha256"] = args.rehearsal_speaker_probe_sha256
            if args.rehearsal_speaker_probe_pool:
                contract["rehearsal_speaker_probe_pool"] = args.rehearsal_speaker_probe_pool
    path = args.out / "contract.json"
    if args.resume and json.loads(path.read_bytes()) != contract:
        raise ValueError("shared fit resume requires the original contract")
    _json(path, contract)
    _json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    if scope:
        _json(Path(os.environ["DISTILL_READY_FILE"]), {"gpu": args.gpu, "memory_mib": args.memory_mib})
    datasets = {part: [encode_utterance(row, args.targets.parent, spec, compiler, model, tokenizer,
                                       keep_flow_tail=flow is not None, anchor_native=args.anchor_native_frames)
                       for row in rows]
                for part, rows in groups.items()}
    contrasts = [row.phones.contrast_weights for row in datasets["train"]
                 if row.phones is not None and row.phones.contrast_weights is not None]
    if bool(contrasts) != (contrast_spec is not None) or (contrasts and (
            contrast_spec["recordings"] != len(contrasts)
            or contrast_spec["supported_slots"] != sum(int(torch.count_nonzero(weights)) for weights in contrasts))):
        raise ValueError("The acoustic phone contrasts differ from the registered training data")
    scale, tail = model.sd.detach().float(), model.fm.U[:, model.fm.K:].detach().float().contiguous()
    phone_readout = load_phone_readout(phone_spec, scale.numel(), torch.device("cuda")) if phone_spec else None
    dimensions = model.out.in_features, model.out.out_features
    encoded_rehearsal = {
        name: {part: encode_rehearsal(rows, pool["capture"], pool["neutral"], spec, compiler, model, tokenizer,
                                      keep_flow_tail=flow is not None,
                                      frame_feedback=args.rehearsal_frame_feedback and part == "train",
                                      anchor_native=args.anchor_native_frames)
               for part, rows in pool["groups"].items()} for name, pool in (rehearsal_sources or {}).items()
    }
    encoding_peak_mib = torch.cuda.max_memory_reserved() / 1024**2
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    adapter = _load_adapter(args.upstream, args.model_dir / "e2/config.json",
                            args.model_dir / "e2/model.safetensors", audit, torch.device("cuda"))
    speaker_probe = None
    if args.rehearsal_speaker_probe:
        speaker_probe = load_rehearsal_speaker_probe(args.rehearsal_speaker_probe,
                                                    args.rehearsal_speaker_probe_sha256, args.rehearsal_sha256)
    if scope:
        rehearsal = {name: {part: label_rehearsal(rows, adapter) for part, rows in pool.items()}
                     for name, pool in encoded_rehearsal.items()}
        fit_supervised(args, scope, started, dimensions, datasets, adapter, scale, tail, rehearsal,
                       speaker_probe=speaker_probe, phone_readout=phone_readout)
        return
    baseline = evaluate(None, datasets["validation"], adapter, scale, tail,
                        human_latent_weight=args.human_latent_weight)
    if rehearsal_sources:
        rehearsal = {name: {part: label_rehearsal(rows, adapter) for part, rows in pool.items()}
                     for name, pool in encoded_rehearsal.items()}
        baseline["rehearsal_validation"] = evaluate_rehearsal(None, rehearsal, adapter, scale, tail)
        print(json.dumps({"arm": "stock", **baseline}), flush=True)
        arms = (args.diagnostic_arm,) if args.diagnostic_arm else ("latent-and-codec", REHEARSAL_ARM)
        metrics = {name: fit_arm(name, args, dimensions, datasets, adapter, scale, tail, rehearsal,
                                 speaker_probe=speaker_probe, phone_readout=phone_readout,
                                 flow=flow, flow_steps=spec.FNSTEP) for name in arms}
    else:
        print(json.dumps({"arm": "stock", **baseline}), flush=True)
        arms = (args.diagnostic_arm,) if args.diagnostic_arm else CODEC_WEIGHT
        metrics = {name: fit_arm(name, args, dimensions, datasets, adapter, scale, tail, phone_readout=phone_readout,
                                 flow=flow, flow_steps=spec.FNSTEP) for name in arms}
    memory = {"text_encoding_peak_reserved_mib": encoding_peak_mib,
              "projection_fit_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}
    _json(args.out / "summary.json", {**contract, "groups": {k: len(v) for k, v in groups.items()},
                                     "frozen_baseline": baseline, "arms": metrics, "memory": memory})


def stage(args):
    torch.set_num_threads(2)
    audit = load_manifest(args.audit, args.audit_sha256)
    summary = load_manifest(args.fit_summary, args.fit_summary_sha256)
    if summary["audit_sha256"] != args.audit_sha256:
        raise ValueError("speech projection and base audit differ")
    verify_assets(args.model_dir, audit)
    base_metadata = base_loader_metadata(args.model_dir)
    candidate = summary["arms"][args.arm]
    projection = args.fit_summary.parent / candidate["candidate"]
    verify(projection, candidate["sha256"])
    values = load_file(args.model_dir / "talker220/model.safetensors")
    tensor = summary.get("changed_tensor", OUTPUT_TENSOR)
    if tensor not in (OUTPUT_TENSOR, FLOW_TENSOR):
        raise ValueError("The speech projection targets an unsupported Talker tensor")
    delta = load_file(projection)[f"{tensor}.delta"]
    base = values[tensor]
    if delta.shape != base.shape or not torch.isfinite(delta).all():
        raise ValueError("projection delta differs from the audited Talker output ABI")
    values[tensor] = (base.float() + args.delta_scale * delta).to(base.dtype)
    if torch.equal(values[tensor], base):
        raise ValueError("projection does not change the native weight")
    args.out.mkdir(mode=0o700)
    # The engine imports the older Talker definition, which reads the base tokenizer at import.
    (args.out / "base").symlink_to((args.model_dir / "base").resolve(strict=True), target_is_directory=True)
    for name in audit["assets"]:
        dest = args.out / name
        dest.parent.mkdir(exist_ok=True)
        if name != "talker220/model.safetensors":
            dest.symlink_to((args.model_dir / name).resolve(strict=True))
    merged = args.out / "talker220/model.safetensors"
    _atomic(merged, lambda stream: stream.write(save(values)))
    _json(args.out / "overlay.json", {"arm": args.arm, "fit_summary_sha256": args.fit_summary_sha256,
                                     "delta_sha256": candidate["sha256"], "base_sha256": summary["base_talker_sha256"],
                                     "merged_sha256": sha256(merged), "voice_sha256": summary["voice_sha256"],
                                     "delta_scale": args.delta_scale,
                                     "rehearsal_sha256": summary.get("rehearsal_sha256"),
                                     "changed_tensor": tensor, "base_loader_metadata": base_metadata})


def verify_capture_model(model_dir, audit, overlay_sha256):
    overlay = None
    if overlay_sha256:
        overlay = load_manifest(model_dir / "overlay.json", overlay_sha256)
        if (overlay["base_sha256"] != audit["assets"]["talker220/model.safetensors"]["sha256"]
                or overlay["voice_sha256"] != audit["conditioning"]["sha256"]
                or overlay["changed_tensor"] not in (OUTPUT_TENSOR, FLOW_TENSOR)
                or overlay["base_loader_metadata"] != base_loader_metadata(model_dir)):
            raise ValueError("native capture overlay differs from the verified voice and Talker ABI")
    verify_assets(model_dir, audit, talker_digest=overlay["merged_sha256"] if overlay else None)
    return overlay


def capture(args):
    audit = load_manifest(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native Talker source differs from its immutable audit")
    overlay = verify_capture_model(args.model_dir, audit, args.overlay_sha256)
    panel = read_panel(args.panel, args.panel_sha256)
    training_arm = overlay["arm"] if overlay else "stock"
    comparison_label = args.comparison_label or training_arm
    if args.leading_breath_frames is not None or args.leading_breath_percent is not None:
        if overlay or args.comparison_label:
            raise ValueError("the leading breath comparison requires the unmodified Talker")
        comparison_label = (f"leading-breath-{args.leading_breath_frames}" if args.leading_breath_frames is not None
                            else f"leading-breath-strength-{args.leading_breath_percent}")
    if args.comparison_label and (overlay is None or comparison_label == "stock"
                                  or not re.fullmatch(r"[a-z0-9-]{1,80}", comparison_label)):
        raise ValueError("comparison labels require a pinned projection and a native run identifier")
    identity = {"audit_sha256": args.audit_sha256, "panel_sha256": args.panel_sha256,
                "overlay_sha256": args.overlay_sha256, "arm": comparison_label, "training_arm": training_arm,
                "projection_sha256": overlay["delta_sha256"] if overlay else None,
                "rehearsal_sha256": overlay.get("rehearsal_sha256") if overlay else None,
                "model": audit["model"], "upstream_commit": audit["source_revision"],
                "voice_sha256": audit["conditioning"]["sha256"]}
    if args.compact_weights:
        from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings

        source = (args.upstream / "sophon_expressive").resolve()
        sys.path.insert(0, str(source))
        spec = importlib.import_module("talker220_model")
        if Path(spec.__file__).resolve() != source / "talker220_model.py":
            raise ValueError("Compact capture requires the audited Talker model source")
        use_host_embeddings(spec)
        keep_graph_weights_in_native_precision(spec, decoder=True)
        identity["weight_storage"] = "host_embeddings_native_graph_precision"
    capture_targets(
        upstream=args.upstream, model_dir=args.model_dir, output=args.out, panel=panel, seed=args.seed,
        lease_gpu=args.gpu, memory_mib=args.memory_mib, max_audio_hours=.25, resume=args.resume, track_cursors=True,
        track_text_memory=args.track_text_memory, track_advance=args.trace_advance,
        leading_breath_frames=args.leading_breath_frames, leading_breath_percent=args.leading_breath_percent,
        identity=identity,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    fit = commands.add_parser("train")
    stage_parser = commands.add_parser("stage")
    capture_parser = commands.add_parser("capture")
    for command in (fit, stage_parser, capture_parser):
        for name in ("audit", "model-dir", "out"):
            command.add_argument(f"--{name}", required=name != "out" or command is not fit, type=Path)
        command.add_argument("--audit-sha256", required=True)
    for command in (fit, capture_parser):
        command.add_argument("--upstream", required=True, type=Path)
        command.add_argument("--gpu", required=True)
        command.add_argument("--memory-mib", required=True, type=int)
        command.add_argument("--seed", default=20261206, type=int)
        command.add_argument("--resume", action="store_true")
    for name in ("targets", "split"):
        fit.add_argument(f"--{name}", required=True, type=Path)
    for name in ("targets-sha256", "split-sha256"):
        fit.add_argument(f"--{name}", required=True)
    fit.add_argument("--epochs", default=4, type=int)
    fit.add_argument("--rank", default=16, type=int)
    fit.add_argument("--rate", default=.0005, type=float)
    fit.add_argument("--native-flow", action="store_true", help="Train the original acoustic flow output projection")
    fit.add_argument("--anchor-native-frames", action="store_true",
                     help="Apply flow updates to captured streaming frames on original-clock targets")
    fit.add_argument("--rehearsal", type=Path)
    fit.add_argument("--rehearsal-sha256")
    fit.add_argument("--rehearsal-weight", default=REHEARSAL_WEIGHT, type=float)
    fit.add_argument("--rehearsal-loss", choices=("codes", "distill", *ACOUSTIC_REHEARSAL_LOSSES), default="codes")
    fit.add_argument("--rehearsal-frame-feedback", action="store_true",
                     help="Rehearse once more with predicted previous frames on the registered text clock")
    fit.add_argument("--rehearsal-acoustic-weight", default=REHEARSAL_ACOUSTIC_WEIGHT, type=float)
    fit.add_argument("--rehearsal-pool-weight", action="append", default=[], metavar="NAME=MULTIPLIER")
    fit.add_argument("--rehearsal-speaker-probe", type=Path)
    fit.add_argument("--rehearsal-speaker-probe-sha256")
    fit.add_argument("--rehearsal-speaker-probe-pool")
    fit.add_argument("--human-latent-weight", default=1., type=float)
    fit.add_argument("--diagnostic-arm", choices=(*CODEC_WEIGHT, REHEARSAL_ARM))
    fit.add_argument("--supervised-arm", choices=(*CODEC_WEIGHT, REHEARSAL_ARM))
    stage_parser.add_argument("--fit-summary", required=True, type=Path)
    stage_parser.add_argument("--fit-summary-sha256", required=True)
    stage_parser.add_argument("--arm", required=True, choices=(*CODEC_WEIGHT, REHEARSAL_ARM))
    stage_parser.add_argument("--delta-scale", type=float, default=1.0)
    capture_parser.add_argument("--panel", required=True, type=Path)
    capture_parser.add_argument("--panel-sha256", required=True)
    capture_parser.add_argument("--overlay-sha256")
    capture_parser.add_argument("--comparison-label")
    capture_parser.add_argument("--compact-weights", action="store_true",
                                help="Keep token embeddings on the host and store weights at native graph precision")
    capture_parser.add_argument("--track-text-memory", action="store_true",
                                help="Retain native cue-conditioned text memory with captured frames")
    capture_parser.add_argument("--trace-advance", action="store_true",
                                help="Record original fractional advance and stop decisions with native frames")
    breath = capture_parser.add_mutually_exclusive_group()
    breath.add_argument("--leading-breath-frames", type=int,
                        help="Compare an experimental dwell limit for the first native breath token")
    breath.add_argument("--leading-breath-percent", type=int,
                        help="Scale the initial native breath feature to the given percent for comparison")
    args = parser.parse_args()
    if args.command == "stage":
        if not math.isfinite(args.delta_scale) or not 0 < args.delta_scale <= 1:
            parser.error("delta scale must be finite and in (0, 1]")
        stage(args)
    elif args.command == "capture":
        capture(args)
    else:
        if (args.out is None) == (args.supervised_arm is None):
            parser.error("provide --out for a diagnostic or select --supervised-arm for a brokered segment")
        if not 1 <= args.epochs <= 12 or not 1 <= args.rank <= 64 or not (math.isfinite(args.rate) and 0 < args.rate <= .01):
            parser.error("invalid shared fit budget")
        if bool(args.rehearsal) != bool(args.rehearsal_sha256):
            parser.error("the rehearsal plan and its digest are required together")
        if args.diagnostic_arm and args.supervised_arm:
            parser.error("choose either a diagnostic or a supervised arm")
        if args.native_flow and args.supervised_arm:
            parser.error("native flow updates require an independently qualified diagnostic run")
        if args.anchor_native_frames and not args.native_flow:
            parser.error("native frame anchoring requires a native flow update")
        if args.rehearsal_frame_feedback and (not args.native_flow or not args.rehearsal
                                             or args.diagnostic_arm != REHEARSAL_ARM or args.rehearsal_loss == "codes"):
            parser.error("frame-feedback rehearsal requires the native flow rehearsal diagnostic and a distribution loss")
        if ((args.diagnostic_arm == REHEARSAL_ARM or args.rehearsal_loss != "codes"
             or args.rehearsal_weight != REHEARSAL_WEIGHT) and not args.rehearsal):
            parser.error("rehearsal controls require a registered replay plan")
        if not math.isfinite(args.rehearsal_weight) or args.rehearsal_weight <= 0:
            parser.error("the rehearsal weight must be finite and positive")
        if not math.isfinite(args.rehearsal_acoustic_weight) or args.rehearsal_acoustic_weight <= 0:
            parser.error("the acoustic rehearsal weight must be finite and positive")
        if (args.rehearsal_acoustic_weight != REHEARSAL_ACOUSTIC_WEIGHT
                and args.rehearsal_loss not in ACOUSTIC_REHEARSAL_LOSSES):
            parser.error("the acoustic rehearsal weight requires acoustics or spectral rehearsal")
        if bool(args.rehearsal_speaker_probe) != bool(args.rehearsal_speaker_probe_sha256):
            parser.error("the speaker probe summary and its digest are required together")
        if args.rehearsal_speaker_probe and args.rehearsal_loss not in ACOUSTIC_REHEARSAL_LOSSES:
            parser.error("the speaker probe requires acoustics or spectral rehearsal")
        if args.rehearsal_speaker_probe_pool and not args.rehearsal_speaker_probe:
            parser.error("speaker probe pool requires a pinned speaker probe")
        args.rehearsal_pool_weights = {}
        for entry in args.rehearsal_pool_weight:
            name, _, value = entry.partition("=")
            try:
                weight = float(value)
            except ValueError:
                parser.error("pool weights require NAME=MULTIPLIER")
            if name in args.rehearsal_pool_weights or not re.fullmatch(r"[a-z0-9-]+", name):
                parser.error("pool weights need distinct, valid pool names")
            if not math.isfinite(weight) or weight <= 0:
                parser.error("pool weights must be finite and positive")
            args.rehearsal_pool_weights[name] = weight
        if not math.isfinite(args.human_latent_weight) or args.human_latent_weight < 0:
            parser.error("the human latent weight must be finite and nonnegative")
        if args.human_latent_weight != 1 and (args.diagnostic_arm or args.supervised_arm) not in {
            "latent-and-codec", REHEARSAL_ARM,
        }:
            parser.error("changing the human latent weight requires a named codec-supervised arm")
        train(args)


if __name__ == "__main__":
    main()
