"""Localize causal E2 mel correction to frames supported by the phase teacher."""

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from fit_paired_whisper_mel import CONTEXT


PACKET_FRAMES = 16
LOW_BAND_CHANNELS = 8


def causal_feature_windows(features, context_frames):
    padded = F.pad(features, (context_frames - 1, 0), mode="replicate")
    return padded.unfold(2, context_frames, 1).permute(0, 2, 1, 3).flatten(2)


def support_feature_count(channels, context_frames, mode):
    if context_frames <= 0:
        raise ValueError("Use a positive causal feature history")
    if mode == "mel":
        return channels * context_frames
    if mode == "packet-history" and context_frames == 2 * PACKET_FRAMES and channels >= LOW_BAND_CHANNELS + 2:
        return channels * PACKET_FRAMES + LOW_BAND_CHANNELS * 9
    raise ValueError("Packet history requires two native packets and absolute sine and cosine features")


def support_features(features, context_frames, mode):
    history = causal_feature_windows(features, context_frames)
    if mode == "mel":
        return history
    channels = features.shape[1]
    support_feature_count(channels, context_frames, mode)
    windows = history.unflatten(-1, (channels, context_frames))
    recent = windows[..., -PACKET_FRAMES:].flatten(-2)
    low = windows[..., :LOW_BAND_CHANNELS, :].unflatten(-1, (2, PACKET_FRAMES))
    phase = windows[..., -2:, :].unflatten(-1, (2, PACKET_FRAMES))
    ramp = torch.linspace(-1., 1., PACKET_FRAMES, device=low.device, dtype=low.dtype)
    centered = low - low.mean(dim=-1, keepdim=True)
    # Exclude steady and linear trends so a normal rise in speech level does not dominate the phase measurement.
    slope = (centered * ramp).sum(dim=-1, keepdim=True) / ramp.square().sum()
    detrended = centered - slope * ramp
    signed = torch.einsum("...bpt,...cpt->...bpc", detrended, phase) * (2. / PACKET_FRAMES)
    scale = detrended.square().mean(dim=-1).clamp_min(.0025).sqrt()
    relative = signed / scale.unsqueeze(-1)
    coherence = (relative[..., 0, :] * relative[..., 1, :]).sum(dim=-1)
    return torch.cat((recent, signed.flatten(-3), relative.flatten(-3), coherence), dim=-1)


class SupportReadout(nn.Module):
    def __init__(self, center, spread):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("spread", spread)
        self.layers = nn.Sequential(nn.Linear(center.numel(), 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, windows):
        normalized = ((windows - self.center) / self.spread).clamp(-5., 5.)
        return self.layers(normalized).squeeze(-1)


class LocalizedResidual(nn.Module):
    def __init__(self, correction, readout, context_frames, support_mode="mel"):
        super().__init__()
        feature_count = correction.center.numel()
        if readout.center.shape != (support_feature_count(feature_count, context_frames, support_mode),):
            raise ValueError("The localization checkpoint must use the correction's causal mel feature clock")
        self.correction = correction
        self.readout = readout
        self.context_frames = max(CONTEXT, context_frames)
        self.support_context = context_frames
        self.support_mode = support_mode

    def support_logits(self, features):
        return self.readout(support_features(features, self.support_context, self.support_mode))

    def residual(self, features):
        support = self.support_logits(features).sigmoid().unsqueeze(1)
        return self.correction.residual(features) * support


def load_localized(correction, weights, context_frames, support_mode="mel"):
    state = load_file(weights)
    readout = SupportReadout(state["center"], state["spread"])
    readout.load_state_dict(state)
    return LocalizedResidual(correction, readout, context_frames, support_mode).eval()
