import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from torch import nn

from training_suite.training.sophon_voice.decoder_alignment import (
    AdapterWindow, auxiliary_losses, project_window, read_windows,
)


class ExampleHardAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(2.))
        self.residual_scale = nn.Parameter(torch.tensor(.5))

    def forward(self, frames):
        # One fixed hard code and one continuous contribution per two mel rows.
        codes = frames[..., 0].repeat_interleave(4, dim=1) + torch.arange(4, device=frames.device).repeat(frames.shape[1])
        logits = torch.stack((codes * self.logit_scale, -codes * self.logit_scale), dim=1)
        selected = logits.argmax(dim=1).float().repeat_interleave(2, dim=1)
        residual = self.residual_scale * frames[..., 1].repeat_interleave(8, dim=1)
        conditioning = (selected[:, None, :] + residual[:, None, :]).expand(-1, 80, -1)
        return logits, conditioning, residual


def test_native_window_crop_and_global_cadence():
    frames = torch.stack((torch.arange(10).float(), torch.zeros(10)), dim=-1)
    adapter = ExampleHardAdapter().eval().requires_grad_(False)
    codes, conditioning = project_window(adapter, frames, AdapterWindow(4, 10, 6, 8))
    # The first emitted code has global index 24. Code 25 and both its mel rows are dropped.
    torch.testing.assert_close(codes[:, 0] / 2, torch.tensor([6., 8., 9., 7., 8., 9., 10.]))
    assert conditioning.shape == (14, 80)


def test_continuous_and_preargmax_losses_reach_distinct_decoder_routes():
    adapter = ExampleHardAdapter().eval().requires_grad_(False)
    window = AdapterWindow(0, 1, 0, 1)
    student = torch.tensor([[-2., 3.]], requires_grad=True)
    with torch.no_grad():
        teacher_codes, teacher_mu = project_window(adapter, torch.tensor([[3., -2.]]), window)
    objective = auxiliary_losses(project_window(adapter, student, window), (teacher_codes.argmax(-1), teacher_mu))
    mel_grad, = torch.autograd.grad(objective["conditioning"], student, retain_graph=True)
    code_grad, = torch.autograd.grad(objective["codes"], student)
    assert mel_grad[0, 0] == 0 and abs(mel_grad[0, 1]) > 0
    assert abs(code_grad[0, 0]) > 0 and code_grad[0, 1] == 0
    assert all(parameter.grad is None for parameter in adapter.parameters())
    with pytest.raises(ValueError, match="frozen evaluation adapter"):
        project_window(adapter.train(), student, window)


def test_invalid_or_partial_native_windows_are_rejected():
    plans = [[0, 3, 0, 2], [0, 5, 2, 4], [0, 5, 4, 5]]
    assert len(read_windows(plans, 5)) == 3
    with pytest.raises(ValueError, match="did not cover"):
        read_windows(plans[:-1], 5)
    with pytest.raises(ValueError, match="emission coverage"):
        read_windows([[0, 4, 0, 2], [0, 5, 3, 5]], 5)
    with pytest.raises(ValueError, match="window bounds"):
        read_windows([[0, 31, 0, 2]], 31)
