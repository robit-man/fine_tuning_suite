"""Command-conditioned HiFT source and decoder feature adaptation.

The original mel and source voicing classification remain pinned. A signed
physical F0 command is supplied to the native source generator and learned
low-rank residuals let the filter use that altered source. All hooks are scoped
to one native decoder window, including gradient-checkpoint replays.
"""
from contextlib import ExitStack
from math import prod

import torch
from torch import nn
from torch.nn import functional as F


class ConditionalFeatureResidual(nn.Module):
    def __init__(self, channels, rank):
        super().__init__()
        self.down = nn.Conv1d(channels, rank, 1)
        self.command = nn.Conv1d(1, rank, 1)
        self.up = nn.Conv1d(rank, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features, command):
        value = features.float()
        normalized = command.float() / 8.
        hidden = F.silu(self.down(value) + self.command(normalized))
        # A feature-relative residual keeps the decoder's learned magnitude
        # scale, while the command gate preserves the exact neutral endpoint.
        scale = value.square().mean(dim=1, keepdim=True).add(1e-8).sqrt()
        delta = scale * torch.tanh(self.up(hidden) / scale)
        active = (command.abs() / 2.).clamp(0., 1.)
        return torch.where(active != 0., features + (delta * active).to(features), features)


class NativeSourceAuthority(nn.Module):
    def __init__(self, hift, rank=32):
        super().__init__()
        channels = [module.out_channels for module in hift.source_downs]
        self.rates = [prod(hift.upsample_rates[:index + 1]) for index in range(len(channels))]
        self.source = nn.ModuleList([ConditionalFeatureResidual(channel, rank) for channel in channels])
        self.post = ConditionalFeatureResidual(hift.conv_post.in_channels, rank)

    @staticmethod
    def frame_command(command, length, rate, reflected):
        """Use absolute per-window frame positions; never stretch to the block length."""
        indices = (torch.arange(length, device=command.device) - int(reflected)).clamp_min(0) // rate
        return command[:, None, indices.clamp_max(command.shape[-1] - 1)]

    def forward(self, hift, mel, excitation, command, final):
        if command.ndim != 2 or not command.shape[-1]:
            raise ValueError("Native source command requires one nonempty time sequence per window")
        if not torch.any(command):
            return hift.decode(mel, excitation, finalize=final)

        def source_hook(action, rate, reflected):
            def hook(_module, _inputs, output):
                control = self.frame_command(command, output.shape[-1], rate, reflected)
                return action(output, control)
            return hook

        def post_hook(_module, inputs):
            features = inputs[0]
            control = self.frame_command(command, features.shape[-1], self.rates[-1], True)
            return (self.post(features, control), *inputs[1:])

        with ExitStack() as hooks:
            for index, (layer, action, rate) in enumerate(zip(hift.source_resblocks, self.source, self.rates, strict=True)):
                hooks.enter_context(layer.register_forward_hook(source_hook(action, rate, index == len(self.source) - 1)))
            hooks.enter_context(hift.conv_post.register_forward_pre_hook(post_hook))
            return hift.decode(mel, excitation, finalize=final)
