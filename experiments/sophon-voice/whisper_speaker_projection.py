"""Keep a spectral whisper update out of fitted speaker-dependent directions."""

from math import isfinite

import numpy as np
import torch

from fit_paired_whisper_mel import verified_file


class SpeakerProjection:
    """Project only spectral shape, keeping the original control's frame level."""

    def __init__(self, axes, norm_cap):
        if (axes.ndim != 2 or axes.shape[1] != 80 or not 0 < len(axes) < 80
                or not torch.isfinite(axes).all() or not isfinite(norm_cap) or norm_cap < 1):
            raise ValueError("Expected finite speaker directions and a bounded norm match")
        if not torch.allclose(axes @ axes.T, torch.eye(len(axes), dtype=axes.dtype), atol=1e-8, rtol=0):
            raise ValueError("Speaker directions must be orthonormal")
        if not torch.allclose(axes.mean(1), torch.zeros(len(axes), dtype=axes.dtype), atol=1e-8, rtol=0):
            raise ValueError("Speaker directions must preserve frame level")
        self.axes = axes
        self.norm_cap = norm_cap

    @classmethod
    def load(cls, path, checksum, norm_cap):
        path = verified_file(path.parent, path.name, checksum)
        with np.load(path, allow_pickle=False) as archive:
            axes = torch.from_numpy(archive["axes"].astype(np.float64))
        return cls(axes, norm_cap)

    def __call__(self, original, whispered, *, match_norm):
        residual = whispered.double() - original
        level = residual.mean(0, keepdim=True)
        shape = residual - level
        corrected = shape - self.axes.T @ (self.axes @ shape)
        if match_norm:
            ratio = shape.norm(dim=0) / corrected.norm(dim=0).clamp_min(1e-8)
            corrected = corrected * ratio.clamp(max=self.norm_cap)
        return (original + level + corrected).to(whispered)
