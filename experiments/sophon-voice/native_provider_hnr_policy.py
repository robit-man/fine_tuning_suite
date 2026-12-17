"""Predict the desired HNR adjustment relative to the current native voice."""

from native_graded_pitch_policy import GradePitchPolicy


class ProviderHarmonicityPolicy(GradePitchPolicy):
    """Combine cue-specific HNR direction with estimated native drift.

    Four causal features immediately before the cue columns contain the
    original and conditioned absolute HNR and their respective voiced support.
    The native offset is subtracted from the requested provider-relative effect.
    """

    def forward(self, features):
        first = features.shape[1] - self.cue_channels - 4
        stock, conditioned, stock_support, conditioned_support = features[:, first:first + 4].split(1, dim=1)
        strength = (features[:, -1:].clamp(0., 1.) * 2.).clamp(max=1.)
        support = stock_support.minimum(conditioned_support).clamp(0., 1.)
        native_offset = (stock - conditioned) * support * strength
        return (super().forward(features) + native_offset).clamp(-8., 8.)
