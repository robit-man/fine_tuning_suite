"""Continuous periodicity controls share the exact constant-command endpoint."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))

from native_periodic_control import frame_controls
from native_periodic_mel import PeriodicMel


def test_periodic_command_clock_and_zero_endpoint():
    torch.manual_seed(19)
    mel = torch.randn(1, 80, 29)
    policy = {'activity_floor': -4.0}
    command = np.tile([0., 4.], (29, 1))
    np.testing.assert_array_equal(frame_controls(mel, command, policy), frame_controls(mel, [0., 4.], policy))
    np.testing.assert_array_equal(
        frame_controls(mel[..., :11], command[:11], policy),
        frame_controls(mel, command, policy)[:11],
    )
    np.testing.assert_array_equal(frame_controls(mel, np.zeros((29, 2)), policy), np.zeros((29, 2)))
    transform = PeriodicMel('cpu')
    pitch = torch.full((1, 29), 180.)
    zeros = torch.zeros_like(pitch)
    assert torch.equal(transform(mel, zeros, pitch_hz=pitch, contrast_db=zeros), mel)
