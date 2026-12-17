"""Native harmonicity controls with a shared signed physical response."""

import torch

from native_harmonicity_control import HarmonicityControl


class SignedHarmonicityControl(HarmonicityControl):
    """Use magnitude-conditioned coefficients and signed residuals.

    The two directions can share the same learned spectral pattern without
    learning a one-direction shortcut when the command magnitude is similar.
    """

    def forward(self, mel, pitch, voice, command):
        positive = super().forward(mel, pitch, voice, command.abs())
        direction = command.sign()
        residual = positive[:, :80] - mel.float()
        return torch.cat((mel.float() + direction * residual, direction * positive[:, 80:]), dim=1)

    def load_negative_response(self, state):
        """Reflect a previously trained negative response into signed coefficients."""
        reflected = {name: value.clone() for name, value in state.items()}
        reflected['input.weight'][:, -1].neg_()
        reflected['output.weight'].neg_()
        reflected['output.bias'].neg_()
        self.load_state_dict(reflected)
