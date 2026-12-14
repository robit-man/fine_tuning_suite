"""Bounded causal gain on the existing Talker whisper correction."""

from dataclasses import dataclass

import numpy as np


def phonation_features(context):
    shape, motion = np.split(context, 2, axis=1)
    bands = [block.mean(axis=1) for block in np.array_split(shape, 8, axis=1)]
    flux = [np.abs(block).mean(axis=1) for block in np.array_split(motion, 8, axis=1)]
    return np.column_stack(bands + flux)


@dataclass(frozen=True)
class WhisperPhonationGain:
    coefficients: np.ndarray
    intercept: float
    reference: float
    spread: float
    maximum_change: float

    def __post_init__(self):
        if (self.coefficients.shape != (16,) or not np.isfinite(self.coefficients).all()
                or not np.isfinite([self.intercept, self.reference, self.spread, self.maximum_change]).all()
                or self.spread <= 0 or not 0 <= self.maximum_change <= .25):
            raise ValueError("Use a finite causal phonation readout and bounded gain")

    @classmethod
    def load(cls, values, maximum_change):
        return cls(np.asarray(values["coefficients"], dtype=np.float64), values["intercept"],
                   values["reference"], values["spread"], maximum_change)

    def __call__(self, context):
        predicted = np.einsum("fi,i->f", phonation_features(context), self.coefficients, dtype=np.float64)
        predicted = np.clip(predicted + self.intercept, -1., 1.)
        deviation = np.clip((self.reference - predicted) / self.spread, -1., 1.)
        return 1. + self.maximum_change * deviation
