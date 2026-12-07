"""Differentiable Talker220 operations for the native voice target pilot.

The inputs are measured in the released checkpoint's native frame space.
A waveform encoder and the original training loss are separate prerequisites.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class TalkerFrames:
    hidden: Tensor
    base_frames: Tensor
    stop_logits: Tensor
    advance_logits: Tensor


def teacher_forced_frames(
    model,
    memory: Tensor,
    memory_padding: Tensor,
    context_lengths: Tensor,
    frames: Tensor,
    frame_mask: Tensor,
    cursors: Tensor,
    registers: Tensor,
    positions: Tensor,
    *,
    lookahead: int,
    condition: Tensor | None = None,
) -> TalkerFrames:
    """Decode aligned frames with the production cursor and causal masks.

    Memory is the native encoder output, including any prepended context.
    Cursors describe the text position *before* each frame. The previous
    target is used as input, with the native register-specific BOS at frame
    zero. Pass the upstream sinusoidal table for the frame positions.
    """
    if frames.ndim != 3 or memory.ndim != 3:
        raise ValueError("frames and memory must be batch-major sequences")
    batch, count, latent_width = frames.shape
    if not batch or not count or latent_width != model.mu.numel():
        raise ValueError("invalid Talker frame shape")
    width = model.bos.numel()
    if memory.shape[0] != batch or memory.shape[2] != width or not memory.shape[1]:
        raise ValueError("invalid Talker memory shape")
    if memory_padding.shape != memory.shape[:2] or memory_padding.dtype != torch.bool:
        raise ValueError("memory padding must be a boolean mask over memory positions")
    if frame_mask.shape != frames.shape[:2] or frame_mask.dtype != torch.bool:
        raise ValueError("frame mask must be boolean and match the frame sequence")
    if not frame_mask[:, 0].all() or (frame_mask[:, 1:] & ~frame_mask[:, :-1]).any():
        raise ValueError("each frame sequence needs at least one frame and only trailing padding")
    if cursors.shape != frames.shape[:2] or cursors.dtype != torch.long or (cursors[frame_mask] < 0).any():
        raise ValueError("valid frames require a nonnegative integer text cursor")
    if any(x.shape != (batch,) or x.dtype != torch.long for x in (context_lengths, registers)):
        raise ValueError("context lengths and registers must be integer vectors")
    if (context_lengths < 0).any() or (context_lengths >= memory.shape[1]).any():
        raise ValueError("context length must leave room for a text position")
    if positions.shape != (count, width):
        raise ValueError("pass the native sinusoid rows for all frame positions")
    if condition is not None and condition.shape != (batch, width):
        raise ValueError("global conditioning must have one vector per sequence")
    if type(lookahead) is not int or lookahead < 0:
        raise ValueError("text lookahead must be a nonnegative integer")

    bos = (model.bos + model.reg(registers)).float()
    previous = torch.where(frame_mask[:, :-1, None], frames[:, :-1], model.mu)
    shifted = model.vin((previous.float() - model.mu) / model.sd).float()
    inputs = torch.cat((bos[:, None], shifted), dim=1) + positions[None]
    if condition is not None:
        inputs = inputs + condition[:, None]

    index = torch.arange(memory.shape[1], device=memory.device) - context_lengths[:, None]
    cursor = torch.where(frame_mask, cursors, 0)
    blocked = memory_padding[:, None] | (index[:, None] > cursor[:, :, None] + lookahead)
    if blocked.all(dim=-1).any():
        raise ValueError("Talker cross-attention needs at least one visible position per frame")
    heads = model.dec.layers[0].multihead_attn.num_heads
    cross_mask = blocked.repeat_interleave(heads, dim=0)
    causal = torch.ones(count, count, dtype=torch.bool, device=frames.device).triu(1)
    # Causality already isolates trailing padding from every valid query.
    hidden = model.ln(model.dec(
        inputs.to(memory.dtype), memory, tgt_mask=causal, memory_mask=cross_mask, tgt_is_causal=True,
    ))
    return TalkerFrames(
        hidden, model.out(hidden).float() * model.sd + model.mu,
        model.stop(hidden).squeeze(-1).float(), model.adv(hidden).float(),
    )


def refine_from_zero(flow, hidden: Tensor, base_frames: Tensor, *, steps: int = 8) -> Tensor:
    """Execute zero-temperature Euler refinement without discarding gradients."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("flow refinement needs a positive step count")
    if hidden.ndim != 2 or base_frames.ndim != 2 or hidden.shape[0] != base_frames.shape[0]:
        raise ValueError("refinement needs matching flat batches of hidden states and frames")
    z = flow.to_z(base_frames)
    front = torch.zeros_like(z[:, :flow.K])
    for step in range(steps):
        time = torch.full((len(z),), step / steps, dtype=torch.float32, device=z.device)
        front = front + flow(front, time, hidden.float()).float() / steps
    return flow.from_z(torch.cat((front, z[:, flow.K:]), dim=-1))


def projection_frame_delta(normalized_delta: Tensor, scale: Tensor, flow_tail: Tensor) -> Tensor:
    """Carry an output head update through the coordinates that native flow preserves."""
    frame_delta = normalized_delta.float() * scale
    return (frame_delta @ flow_tail) @ flow_tail.T


def masked_flow_matching_loss(
    flow,
    hidden: Tensor,
    native_targets: Tensor,
    frame_mask: Tensor,
    times: Tensor,
    start: Tensor,
) -> Tensor:
    """Experimental linear-path velocity loss in the checkpoint's flow basis.

    A caller supplies both interpolation times and source samples so runs can
    compare zero-start and Gaussian-start controls with reproducible seeds.
    """
    if hidden.ndim != 3 or native_targets.ndim != 3 or hidden.shape[:2] != native_targets.shape[:2]:
        raise ValueError("hidden states and native targets must align by batch and frame")
    if frame_mask.dtype != torch.bool or frame_mask.shape != hidden.shape[:2] or not frame_mask.any():
        raise ValueError("flow supervision needs at least one valid frame")
    if times.shape != frame_mask.shape or start.shape != (*frame_mask.shape, flow.K):
        raise ValueError("flow times and start samples must align with the native targets")

    t = times[frame_mask].float()
    source = start[frame_mask].float()
    end = flow.to_z(native_targets[frame_mask])[:, :flow.K]
    if not torch.isfinite(t).all() or not ((0 <= t) & (t <= 1)).all():
        raise ValueError("flow interpolation times must be finite and in [0, 1]")
    velocity = end - source
    prediction = flow(source + t[:, None] * velocity, t, hidden[frame_mask].float())
    return F.mse_loss(prediction.float(), velocity)
