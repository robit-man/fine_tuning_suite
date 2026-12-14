"""Supervise word pitch through the frozen original Talker acoustic path."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass
import importlib
import os

import torch
from torch.nn import functional as F

from audit_opening_breath import read_pinned
from fit_e2_reference_residual import differentiate_chunk
from fit_talker_code_targets import emit


PITCH_SCALE_ST = 3.
PITCH_LOSS_WEIGHT = .25


def read_contexts(path, checksum, rows, links):
    source = read_pinned(path, checksum)
    by_recording = {row["pair"]["human_recording"]: key for key, row in rows.items()}
    if len(by_recording) != len(rows):
        raise ValueError("the native optimizer pair must identify a unique directed recording")
    contexts = defaultdict(list)
    seen = set()
    for row in source["rows"]:
        recordings = row["recordings"]
        key = by_recording.get(recordings["human_directed"])
        if key is None:
            raise ValueError("word pitch targets must stay inside the native optimizer registration")
        link = links[key]
        identity = (row["script_sha256"], row["style"], row["actor"], recordings["native"])
        if identity != (link["text_sha256"], link["style"], link["speaker_id"], link["native_reference"]):
            raise ValueError(f"word pitch target does not match delivery recording {key}")
        context = (key, row["word_index"])
        if context in seen:
            raise ValueError(f"duplicate word pitch target {context}")
        seen.add(context)
        contexts[key].append(row)
    return contexts


def load_engine(model_path, *, replay=False):
    os.environ.update(SOPHON_MODEL_DIR=str(model_path), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      E2V2_CFG="0", E2V2_KVC="1" if replay else "0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    engine = importlib.import_module("engine220")
    core = engine.Core()
    with core.cv:
        core.stop = True
        core.cv.notify_all()
    core.th.join()
    for model in (core.m, core.m2, core.dec, core.aff, core.hift):
        model.eval().requires_grad_(False)
    if not replay:
        core.hift.f0_predictor.to(torch.float64)
    return engine, core


@dataclass
class PitchAnchor:
    frames: torch.Tensor
    teacher_reference: torch.Tensor
    mels: list
    streams: dict
    word_frames: list
    target_st: torch.Tensor
    reference_st: torch.Tensor
    word_indices: list[int]


def local_pitch(pitch, frames):
    semitones = 12 * pitch.clamp_min(40).log2()
    return torch.stack([semitones[center].median() - semitones[neighbors].median() for center, neighbors in frames])


def pitch_prediction(core, mels, estimator=None):
    predictor = core.hift.f0_predictor if estimator is None else estimator
    return predictor(mels.to(torch.float64), finalize=True)[0].float()


@torch.no_grad()
def prepare_pitch(engine, core, example, teacher_reference, contexts, *, estimator=None):
    frames, _, codes, _ = example
    frames = frames.cuda()
    _, conditioning, _ = emit(core.m2, frames, len(codes))
    if conditioning.shape[-1] != 2 * len(codes):
        raise ValueError("word pitch supervision requires the original 20 ms mel clock")
    stream = engine.Render(core, "en").v2
    stream.use_graph = False
    # The training mirror follows the eager estimator even when native replay uses KV caching.
    generate = getattr(stream, "gen0_kvc", stream.gen)
    centers = (torch.arange(conditioning.shape[-1], device=conditioning.device) + .5) * .02
    masks = []
    contexts_with_masks = []
    for row in contexts:
        left, focus, right = [(centers >= lo) & (centers < hi) for lo, hi in row["clocks"]["human_directed"]]
        if not left.any() or not focus.any() or not right.any():
            continue
        masks.append((left, focus, right))
        contexts_with_masks.append(row)
    if not masks:
        return None
    tracked = torch.stack(masks[0]).any(0)
    for mask in masks[1:]:
        tracked |= torch.stack(mask).any(0)
    selected_blocks = set((tracked.nonzero().flatten() // stream.ch).tolist())
    streams, mels = {}, []
    for index, chunk in enumerate(conditioning[None].split(stream.ch, dim=-1)):
        if index in selected_blocks:
            before = copy(stream)
            before.chunks = list(stream.chunks)
            mirror = differentiate_chunk(before, chunk, recompute=False)
            streams[index] = before
        actual = generate(chunk)
        if index in selected_blocks:
            torch.testing.assert_close(actual, mirror, rtol=1e-5, atol=2e-6)
        mels.append(actual)
    f0 = pitch_prediction(core, torch.cat(mels, dim=-1), estimator)
    word_frames, targets, word_indices = [], [], []
    voiced = f0 > 55
    for (left, focus, right), context in zip(masks, contexts_with_masks, strict=True):
        if min(int((side & voiced).sum()) for side in (left, focus, right)) >= 2:
            word_frames.append((focus & voiced, (left | right) & voiced))
            targets.append(context["pitch"]["human_directed"]["relative_semitones"])
            word_indices.append(context["word_index"])
    if not word_frames:
        return None
    target = f0.new_tensor(targets)
    return PitchAnchor(frames, teacher_reference, mels, streams, word_frames, target, local_pitch(f0, word_frames),
                       word_indices)


def render_relative_pitch(core, anchor, predicted, *, training, estimator=None):
    _, conditioning, _ = emit(core.m2, anchor.frames + (predicted - anchor.teacher_reference),
                              sum(mel.shape[-1] for mel in anchor.mels) // 2)
    mels = list(anchor.mels)
    width = next(iter(anchor.streams.values())).ch
    for index, before in anchor.streams.items():
        start = index * width
        current = conditioning[None, :, start:start + mels[index].shape[-1]]
        mels[index] = differentiate_chunk(before, current, recompute=training)
    return local_pitch(pitch_prediction(core, torch.cat(mels, dim=-1), estimator), anchor.word_frames)


def pitch_loss(core, anchor, predicted, *, training, absolute_error=False):
    pitch = render_relative_pitch(core, anchor, predicted, training=training)
    if training and absolute_error:
        loss = F.l1_loss(pitch, anchor.target_st) / PITCH_SCALE_ST
    else:
        loss = F.smooth_l1_loss(pitch / PITCH_SCALE_ST, anchor.target_st / PITCH_SCALE_ST)
    error = pitch.detach() - anchor.target_st
    wanted = anchor.target_st - anchor.reference_st
    moved = pitch.detach() - anchor.reference_st
    rise, fall = wanted >= 1., wanted <= -1.
    return PITCH_LOSS_WEIGHT * loss, {
        "pitch_loss": loss,
        "pitch_error_sum_st": error.abs().sum(),
        "pitch_contexts": error.numel(),
        "pitch_rises": rise.sum(), "pitch_falls": fall.sum(),
        "pitch_rises_correct": (rise & (moved > 0)).sum(),
        "pitch_falls_correct": (fall & (moved < 0)).sum(),
    }


def trajectory_pitch_loss(core, anchor, predicted, native_st, *, training, strength=1.):
    """Correct material recorded errors and preserve pitch already close to the target."""
    from prepare_delivery_word_pitch import MATERIAL_SEMITONES

    movement = render_relative_pitch(core, anchor, predicted, training=training) - anchor.reference_st
    desired = anchor.target_st - native_st
    material = desired.abs() >= MATERIAL_SEMITONES
    near = ~material
    material_count, near_count = material.sum(), near.sum()
    desired = desired * strength
    correction = F.smooth_l1_loss(movement[material] / PITCH_SCALE_ST, desired[material] / PITCH_SCALE_ST, reduction="sum")
    correction = correction / material_count.clamp_min(1)
    near_movement = movement[near].abs().sum()
    preservation = near_movement / (MATERIAL_SEMITONES * near_count.clamp_min(1))
    groups = (material_count > 0).float() + (near_count > 0).float()
    loss = (correction + preservation) / groups
    error = (movement.detach() - desired).abs()
    return PITCH_LOSS_WEIGHT * loss, {
        "pitch_loss": loss, "pitch_contexts": error.numel(), "pitch_error_sum_st": error.sum(),
        "pitch_correction_loss": correction, "pitch_preservation_loss": preservation,
        "pitch_material_contexts": material_count, "pitch_material_error_sum_st": error[material].sum(),
        "pitch_near_contexts": near_count, "pitch_near_movement_sum_st": near_movement.detach(),
    }
