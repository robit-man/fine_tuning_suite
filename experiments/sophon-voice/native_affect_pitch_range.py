"""Control voiced pitch range while keeping native mel spectra and time unchanged."""

from collections import defaultdict
from math import expm1, isfinite

import torch


class PitchRangeState:
    """Anchor the native source contour using the first ready value of each frame."""

    def __init__(self, log_range_change, floor):
        self.scale_delta = expm1(log_range_change)
        self.floor = floor
        self.corrections = None
        self.voiced_sum = 0.
        self.voiced_count = 0

    def shift(self, pitch, start):
        if pitch.ndim != 1 or not torch.isfinite(pitch).all() or start < 0:
            raise ValueError("Pitch range requires finite native frame values and a valid offset")
        known = 0 if self.corrections is None else len(self.corrections)
        end = start + len(pitch)
        if start > known:
            raise ValueError("Native pitch range lost synchronization with the original packet stream")
        if not len(pitch):
            return pitch
        if end > known:
            new = pitch[known - start:]
            voiced = new > self.floor
            logarithm = new.clamp_min(self.floor).log2()
            voiced_sum = (logarithm * voiced).cumsum(dim=0) + self.voiced_sum
            voiced_count = voiced.cumsum(dim=0) + self.voiced_count
            center = voiced_sum / voiced_count.clamp_min(1)
            correction = self.scale_delta * (logarithm - center)
            correction = torch.where(voiced, correction, 0.)
            self.corrections = correction if self.corrections is None else torch.cat((self.corrections, correction))
            self.voiced_sum, self.voiced_count = voiced_sum[-1], voiced_count[-1]
        factor = torch.exp2(self.corrections[start:end])
        return torch.where(pitch > self.floor, (pitch * factor).clamp_min(self.floor + .001), pitch)


def pitch_range_vocoder(native_batch, strength, log_range_change):
    if strength == 0.:
        return native_batch
    if not (isfinite(strength) and 0. < strength <= 1.5 and isfinite(log_range_change)):
        raise ValueError("Use a finite fitted pitch range and a registered strength")
    if log_range_change == 0.:
        return native_batch
    streams = {}

    def batch(hift, requests):
        groups = defaultdict(list)
        for render, offset, final in requests:
            groups[render.mel_cum.shape[-1] - offset, bool(final)].append((render, offset))
        ordered = iter(groups.items())
        floor = max(65., hift.m_source.l_sin_gen.voiced_threshold)

        def apply(_module, _inputs, pitch):
            (width, _final), group = next(ordered)
            if pitch.ndim != 2 or len(pitch) != len(group) or pitch.shape[-1] > width:
                raise ValueError("Pitch range control encountered unexpected native batching")
            result = []
            for (render, offset), original in zip(group, pitch, strict=True):
                if render not in streams:
                    streams[render] = PitchRangeState(strength * log_range_change, floor)
                result.append(streams[render].shift(original, offset))
            return torch.stack(result)

        with hift.f0_predictor.register_forward_hook(apply):
            audio = native_batch(hift, requests)
        if next(ordered, None) is not None:
            raise ValueError("Native HiFT left an unprocessed pitch-range window")
        return audio

    return batch
