"""Features and inference for an observation-only HiFT voicing classifier."""

import math

import torch


FEATURE_NAMES = ("log_hz", "previous_log_change", "following_log_change", "local_log_range", "local_log_curvature")


def voicing_features(pitch):
    """Use only pitch predictions already returned for the current native call."""
    if pitch.ndim != 2 or not pitch.shape[-1]:
        raise ValueError("native voicing requires a batch of nonempty pitch vectors")
    values = pitch.clamp_min(1.).log2()
    left = torch.cat((values[:, :1], values[:, :-1]), dim=-1)
    right = torch.cat((values[:, 1:], values[:, -1:]), dim=-1)
    high = torch.maximum(values, torch.maximum(left, right))
    low = torch.minimum(values, torch.minimum(left, right))
    return torch.stack((values, (values - left).abs(), (right - values).abs(), high - low,
                        (2 * values - left - right).abs()), dim=-1)


class NativeVoicingGate:
    def __init__(self, parameters, *, device):
        if tuple(parameters["features"]) != FEATURE_NAMES:
            raise ValueError("runtime voicing features differ from the fit")
        self.mean, self.scale, self.coef = (
            torch.tensor(parameters[name], dtype=torch.float64, device=device) for name in ("mean", "scale", "coefficients"))
        self.bias = parameters["intercept"]
        self.cutoff = parameters["minimum_probability"]
        if (not all(value.shape == (len(FEATURE_NAMES),) and torch.isfinite(value).all()
                    for value in (self.mean, self.scale, self.coef)) or torch.any(self.scale <= 0)
                or not math.isfinite(self.bias) or not 0. < self.cutoff <= 1.):
            raise ValueError("runtime voicing gate parameters must be finite and calibrated")

    def __call__(self, pitch):
        scaled = (voicing_features(pitch) - self.mean) / self.scale
        probability = (scaled @ self.coef + self.bias).sigmoid()
        return probability >= self.cutoff
