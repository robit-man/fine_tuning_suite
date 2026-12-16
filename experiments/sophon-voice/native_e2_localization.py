"""Localize causal E2 mel correction to frames supported by the phase teacher."""

from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from fit_paired_whisper_mel import CONTEXT


def causal_feature_windows(features, context_frames):
    padded = F.pad(features, (context_frames - 1, 0), mode="replicate")
    return padded.unfold(2, context_frames, 1).permute(0, 2, 1, 3).flatten(2)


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
    def __init__(self, correction, readout, context_frames):
        super().__init__()
        feature_count = correction.center.numel()
        if context_frames <= 0 or readout.center.shape != (feature_count * context_frames,):
            raise ValueError("The localization checkpoint must use the correction's causal mel feature clock")
        self.correction = correction
        self.readout = readout
        self.context_frames = max(CONTEXT, context_frames)
        self.support_context = context_frames

    def support_logits(self, features):
        return self.readout(causal_feature_windows(features, self.support_context))

    def residual(self, features):
        support = self.support_logits(features).sigmoid().unsqueeze(1)
        return self.correction.residual(features) * support


def load_localized(correction, weights, context_frames):
    state = load_file(weights)
    readout = SupportReadout(state["center"], state["spread"])
    readout.load_state_dict(state)
    return LocalizedResidual(correction, readout, context_frames).eval()
