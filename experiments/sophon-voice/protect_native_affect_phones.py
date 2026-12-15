"""Keep the original Talker excitation and unvoiced transitions during affect replay."""

import torch
from torch.nn import functional as F

from fit_fixed_effort_decoder import transform


def voiced_interiors(f0, frames, threshold):
    """Require a stable voiced interior on the original vocoder's available pitch clock."""
    if f0.ndim != 2 or f0.shape[-1] > frames:
        raise ValueError("The native pitch clock cannot exceed the available decoder mel frames")
    if f0.shape[-1] == 0:
        return f0.new_zeros((f0.shape[0], frames), dtype=torch.bool)
    voiced = F.pad((f0 > threshold), (2, 2), value=False)
    neighbors = voiced.unfold(-1, 5, 1)
    interior = neighbors.all(-1)
    return F.pad(interior, (0, frames - f0.shape[-1]), value=False)


def protected_packet_control(native_batch, strength, weights):
    if strength == 0:
        return native_batch

    def batch(hift, windows):
        predict_f0 = hift.f0_predictor
        original_pitch = predict_f0.forward
        original_inference = hift.inference

        def inference(speech_feat, finalize):
            predict_f0.to(torch.float64)
            pitch = original_pitch(speech_feat.to(torch.float64), finalize=finalize)
            floor = hift.m_source.l_sin_gen.voiced_threshold
            allowed = voiced_interiors(pitch, speech_feat.shape[-1], floor)
            if not allowed.any():
                return original_inference(speech_feat=speech_feat, finalize=finalize)
            candidate = torch.stack([transform(item, weights, strength) for item in speech_feat])
            modified = torch.where(allowed[:, None], candidate, speech_feat)

            def keep_pitch(value, finalize):
                if value.shape != speech_feat.shape:
                    raise RuntimeError("Protected decoder changed the original excitation clock")
                return pitch.to(value)

            predict_f0.forward = keep_pitch
            try:
                return original_inference(speech_feat=modified, finalize=finalize)
            finally:
                predict_f0.forward = original_pitch

        hift.inference = inference
        try:
            return native_batch(hift, windows)
        finally:
            hift.inference = original_inference

    return batch
