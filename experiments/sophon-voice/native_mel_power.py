"""Normalize pitch-shifted mel frames to their original local power."""

import math

import torch


class PowerNormalizedPitch:
    def __init__(self, pitch, max_correction_db):
        if not math.isfinite(max_correction_db) or max_correction_db <= 0:
            raise ValueError("Pitch power normalization needs a finite positive correction limit")
        self.pitch = pitch
        self.limit = max_correction_db * math.log(10) / 20

    def __call__(self, speech_feat, semitones):
        shifted = self.pitch(speech_feat, semitones)
        before = torch.logsumexp(2 * speech_feat.float(), dim=-2, keepdim=True)
        after = torch.logsumexp(2 * shifted.float(), dim=-2, keepdim=True)
        gain = ((before - after) * .5).clamp(-self.limit, self.limit)
        return shifted + gain.to(shifted)
