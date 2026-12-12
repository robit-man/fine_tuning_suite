"""Features and inference for an observation-only HiFT voicing classifier."""

import math

import torch


FEATURE_NAMES = ("log_hz", "previous_log_change", "following_log_change", "local_log_range", "local_log_curvature")
SPECTRAL_FEATURE_NAMES = ("mean_log_mel", "low_relative_mel", "low_mid_relative_mel", "high_mid_relative_mel",
                          "high_relative_mel", "log_spectral_flatness", "mel_band_roughness", "previous_mel_flux")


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


def spectral_voicing_features(mel, frames):
    """Summarize the original 80-band log mel that HiFT has already received."""
    if mel.ndim != 3 or mel.shape[1] != 80 or not 0 < frames <= mel.shape[-1]:
        raise ValueError("spectral voicing requires matching original mel and voiced-clock geometry")
    current = mel[:, :, :frames]
    average = current.mean(dim=1)
    bands = [band.mean(dim=1) - average for band in current.split(20, dim=1)]
    flatness = 2 * average - torch.logsumexp(2 * current, dim=1) + math.log(current.shape[1])
    roughness = (current[:, 1:] - current[:, :-1]).abs().mean(dim=1)
    previous = torch.cat((current[:, :, :1], current[:, :, :-1]), dim=-1)
    flux = (current - previous).abs().mean(dim=1)
    return torch.stack((average, *bands, flatness, roughness, flux), dim=-1)


class NativeVoicingGate:
    def __init__(self, parameters, *, device):
        names = tuple(parameters["features"])
        if names not in (FEATURE_NAMES, FEATURE_NAMES + SPECTRAL_FEATURE_NAMES):
            raise ValueError("runtime voicing features differ from the fit")
        self.uses_mel = names != FEATURE_NAMES
        self.mean, self.scale, self.coef = (
            torch.tensor(parameters[name], dtype=torch.float64, device=device) for name in ("mean", "scale", "coefficients"))
        self.bias = parameters["intercept"]
        self.cutoff = parameters["minimum_probability"]
        if (not all(value.shape == (len(names),) and torch.isfinite(value).all()
                    for value in (self.mean, self.scale, self.coef)) or torch.any(self.scale <= 0)
                or not math.isfinite(self.bias) or not 0. < self.cutoff <= 1.):
            raise ValueError("runtime voicing gate parameters must be finite and calibrated")

    def __call__(self, pitch, mel=None):
        features = voicing_features(pitch)
        if self.uses_mel:
            if mel is None:
                raise ValueError("spectral voicing requires the original native mel")
            features = torch.cat((features, spectral_voicing_features(mel.to(dtype=pitch.dtype), pitch.shape[-1])), dim=-1)
        scaled = (features - self.mean) / self.scale
        probability = (scaled @ self.coef + self.bias).sigmoid()
        return probability >= self.cutoff
