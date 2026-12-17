"""Fixed-shape causal inference for the paired native pitch controller.

The model's finite receptive field permits each output frame to be evaluated
using the same preceding input window regardless of the streaming prefix.
Batching fixed-size frame windows avoids shape-dependent kernel rounding.
"""
from contextlib import contextmanager

import torch


@contextmanager
def strict_control_precision():
    """Use full FP32 arithmetic for this control path only."""
    previous = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cudnn.allow_tf32
    deterministic = torch.backends.cudnn.deterministic
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        yield
    finally:
        torch.set_float32_matmul_precision(previous)
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.deterministic = deterministic


def receptive_frames(module):
    """Input frames consumed by the explicit causal residual stack."""
    return 1 + sum(block.padding for block in module.blocks)


def fixed_causal_frames(forward, tensors, history, tile=16):
    """Evaluate one chronological stream with invariant per-frame input shape.

    Early frames must use the model's actual prefix padding. Later frames use
    exactly their finite receptive window, with partial batches padded to the
    same tile size. No output depends on an unavailable future frame.
    """
    if history < 1 or tile < 1 or not tensors:
        raise ValueError('Require a positive causal window, tile and inputs')
    length = tensors[0].shape[-1]
    if length < 1 or any(x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != length for x in tensors):
        raise ValueError('Expected one nonempty native mel stream and matching input clocks')
    early = min(history - 1, length)
    outputs = [forward(*(x[..., :end] for x in tensors))[..., -1:] for end in range(1, early + 1)]
    if length >= history:
        windows = [x[0].unfold(-1, history, 1).transpose(0, 1) for x in tensors]
        count = length - history + 1
        for start in range(0, count, tile):
            actual = min(tile, count - start)
            batch = []
            for values in windows:
                part = values[start:start + actual].contiguous()
                if actual < tile:
                    part = torch.cat((part, part[-1:].expand(tile - actual, -1, -1)), dim=0)
                batch.append(part)
            output = forward(*batch)[:actual, :, -1]
            outputs.append(output.T.contiguous()[None])
    return torch.cat(outputs, dim=-1)


def streaming_pitch_control(encoder, mapper, mel, command, tile=16):
    """Run the learned encoder and mapper with exact chronological windows."""
    if command.shape != (1, 1, mel.shape[-1]):
        raise ValueError('The signed pitch command must share the native mel frame clock')
    with strict_control_precision():
        def pitch_features(frames):
            pitch, voice = encoder.estimate(encoder(frames))
            return torch.cat((pitch, voice), dim=1)

        encoded = fixed_causal_frames(pitch_features, (mel,), receptive_frames(encoder), tile)
        pitch, voice = encoded.split(1, dim=1)
        conditioned = fixed_causal_frames(mapper, (mel, pitch, voice, command), receptive_frames(mapper), tile)
    return conditioned, pitch, voice
