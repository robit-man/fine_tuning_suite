"""Regression checks for the paired native acoustic retention objective."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('safetensors')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/sophon-voice'))

from fit_native_e2_gain_rehearsal import paired_stock_terms
from fit_native_e2_gain_retention import joint_backward, protect_paired_gradient


def test_conflicting_update_retains_orthogonal_source_correction():
    source = [torch.tensor([-3., 4.])]
    stock = [torch.tensor([2., 0.])]
    result, = protect_paired_gradient(source, stock, torch.tensor(1.))
    torch.testing.assert_close(result, torch.tensor([1., 4.]))
    assert torch.dot(result, stock[0]) >= 0


def test_stock_identity_and_agreed_phone_frames_leave_measured_disagreements_unconstrained():
    stock = torch.tensor([[3., 0.], [0., 3.]]).log_softmax(dim=-1)
    measured = torch.tensor([[4., 0.], [4., 0.]]).log_softmax(dim=-1)
    predicted = torch.tensor([[3., 0.], [4., 0.]], requires_grad=True).log_softmax(dim=-1)
    voice = torch.tensor([1., 0.])
    cosine, phone, fraction = paired_stock_terms(voice, predicted, voice, stock, measured)
    assert cosine.item() == 1 and fraction.item() == .5
    torch.testing.assert_close(phone, torch.tensor(0.), atol=1e-6, rtol=0)


def test_joint_gradient_removes_conflict_and_keeps_unpaired_call_contract():
    parameter = torch.nn.Parameter(torch.tensor([0., 0.]))
    primary = -3 * parameter[0] + 4 * parameter[1]
    level = parameter.sum() * 0
    waveform = parameter.sum() * 0
    paired = 2 * parameter[0]
    report = joint_backward(primary, level, waveform, [parameter], 1., paired=paired)
    assert len(report) == 5
    torch.testing.assert_close(parameter.grad, torch.tensor([2., 4.]))
    parameter.grad = None
    report = joint_backward(-3 * parameter[0] + 4 * parameter[1], parameter.sum() * 0,
                            parameter.sum() * 0, [parameter], 1.)
    assert len(report) == 5
    torch.testing.assert_close(parameter.grad, torch.tensor([-3., 4.]))
