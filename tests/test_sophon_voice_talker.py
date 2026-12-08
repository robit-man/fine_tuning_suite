import pytest

torch = pytest.importorskip("torch")
from torch import nn

from training_suite.training.sophon_voice.talker import (
    masked_flow_matching_loss,
    projection_frame_delta,
    refine_from_zero,
    teacher_forced_frames,
)


class TinyTalker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor([0.3, -0.8, 1.9]))
        self.register_buffer("sd", torch.tensor([1.2, 2.5, 0.7]))
        self.bos = nn.Parameter(torch.tensor([-0.2, 0.1, 0.3, -0.4]))
        self.reg = nn.Embedding(2, 4)
        self.vin = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
        layer = nn.TransformerDecoderLayer(4, 2, dim_feedforward=12, batch_first=True, norm_first=True, dropout=0.0)
        self.dec = nn.TransformerDecoder(layer, 2)
        self.ln = nn.LayerNorm(4)
        self.out = nn.Linear(4, 3)
        self.stop = nn.Linear(4, 1)
        self.adv = nn.Linear(4, 4)


@pytest.fixture
def sequence():
    rng = torch.Generator().manual_seed(421)
    return {
        "memory": torch.randn(2, 6, 4, generator=rng),
        "memory_padding": torch.tensor([[False, False, False, False, False, True], [False] * 6]),
        "context_lengths": torch.tensor([1, 0]),
        "frames": torch.randn(2, 4, 3, generator=rng),
        "frame_mask": torch.tensor([[True, True, True, True], [True, True, True, False]]),
        "cursors": torch.tensor([[0, 1, 1, 2], [0, 1, 2, -1]]),
        "registers": torch.tensor([0, 1]),
        "positions": torch.randn(4, 4, generator=rng),
        "lookahead": 1,
        "condition": torch.randn(2, 4, generator=rng),
    }


def test_alignment_masks_future_input_and_other_sessions(sequence):
    model = TinyTalker().eval()
    first = teacher_forced_frames(model, **sequence)
    changed = {**sequence, "frames": sequence["frames"].clone(), "memory": sequence["memory"].clone()}
    changed["frames"][0, 2:] += 9
    changed["memory"][0, 4:] += 30
    second = teacher_forced_frames(model, **changed)
    # The first three predictions cannot see target frames 2 or 3 as inputs.
    # Token index 4 also lies outside their per-frame text lookahead.
    torch.testing.assert_close(first.hidden[0, :3], second.hidden[0, :3], rtol=0, atol=0)
    torch.testing.assert_close(first.hidden[1], second.hidden[1], rtol=0, atol=0)
    assert not torch.equal(first.hidden[0, 3], second.hidden[0, 3])
    assert first.base_frames.shape == (2, 4, 3)
    assert first.stop_logits.shape == (2, 4)
    assert first.advance_logits.shape == (2, 4, 4)


def test_selected_layers_train_and_native_scales_stay_frozen(sequence):
    model = TinyTalker().eval().requires_grad_(False)
    model.dec.layers[-1].requires_grad_(True)
    model.stop.requires_grad_(True)
    initial = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    output = teacher_forced_frames(model, **sequence)
    keep = sequence["frame_mask"]
    expected_stop = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    loss = (output.base_frames[keep] - sequence["frames"][keep]).square().mean()
    loss = loss + nn.functional.binary_cross_entropy_with_logits(output.stop_logits[keep], expected_stop)
    loss.backward()
    assert model.dec.layers[-1].linear2.weight.grad.norm() > 0
    assert model.stop.weight.grad.norm() > 0
    assert model.out.weight.grad is None
    optimizer.step()
    changed = {name for name, tensor in model.state_dict().items() if not torch.equal(tensor, initial[name])}
    assert changed
    assert all(name.startswith(("dec.layers.1.", "stop.")) for name in changed)


class TinyFlow(nn.Module):
    K = 2

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor([3.0, 2.0, 1.0]))
        self.register_buffer("U", torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
        self.register_buffer("ws", torch.tensor([1.0, 2.0, 0.5]))
        self.scale = nn.Parameter(torch.tensor(0.5))

    def to_z(self, value):
        return ((value.float() - self.mu) @ self.U) / self.ws

    def from_z(self, value):
        return (value * self.ws) @ self.U.T + self.mu

    def forward(self, source, times, hidden):
        return self.scale * hidden[:, :2]


def test_refinement_keeps_unmodelled_native_coordinates():
    flow = TinyFlow()
    hidden = torch.tensor([[6.0, -2.0, 7.0]], requires_grad=True)
    base = torch.tensor([[1.0, 2.0, 5.0]], requires_grad=True)
    result = refine_from_zero(flow, hidden, base)
    expected = torch.cat((hidden[:, :2] * flow.scale, flow.to_z(base)[:, 2:]), dim=-1)
    torch.testing.assert_close(result, flow.from_z(expected), rtol=0, atol=0)
    result.sum().backward()
    assert flow.scale.grad != 0
    torch.testing.assert_close(base.grad, torch.tensor([[0.0, 0.0, 1.0]]))


def test_merged_projection_delta_preserves_the_flow_coordinates():
    flow = TinyFlow().eval()
    normalized_update = torch.tensor([[0.8, -0.6, 0.2]], requires_grad=True)
    base = torch.tensor([[1.0, 3.0, -2.0]])
    hidden = torch.tensor([[1.0, -0.2, 2.0]])
    scale = torch.tensor([2.0, 0.4, 0.25])
    changed = refine_from_zero(flow, hidden, base + normalized_update * scale)
    frozen = refine_from_zero(flow, hidden, base)
    delta = projection_frame_delta(normalized_update, scale, flow.U[:, flow.K:])
    torch.testing.assert_close(frozen + delta, changed)
    delta.sum().backward()
    torch.testing.assert_close(normalized_update.grad, torch.tensor([[0.0, 0.0, 0.25]]))


def test_velocity_supervision_ignores_padded_frames_in_native_basis():
    flow = TinyFlow()
    keep = torch.tensor([[True, False]])
    native = torch.tensor([[[1.0, 6.0, 5.0], [torch.nan] * 3]])
    hidden = torch.tensor([[[2.0, 2.0, 0.0], [torch.nan] * 3]], requires_grad=True)
    times = torch.tensor([[0.4, torch.nan]])
    start = torch.tensor([[[1.0, -0.5], [torch.nan, torch.nan]]])
    loss = masked_flow_matching_loss(flow, hidden, native, keep, times, start)
    velocity = flow.to_z(native[keep])[:, :2] - start[keep]
    expected = (hidden[keep][:, :2] * flow.scale - velocity).square().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert flow.scale.grad != 0
    assert torch.isfinite(hidden.grad).all() and torch.count_nonzero(hidden.grad[~keep]) == 0


def test_invalid_padding_or_timing_fails_before_training(sequence):
    model = TinyTalker().eval()
    sequence["frame_mask"][0] = torch.tensor([True, False, True, True])
    with pytest.raises(ValueError, match="trailing padding"):
        teacher_forced_frames(model, **sequence)
    with pytest.raises(ValueError, match="interpolation times"):
        masked_flow_matching_loss(
            TinyFlow(), torch.zeros(1, 1, 3), torch.zeros(1, 1, 3), torch.ones(1, 1, dtype=torch.bool),
            torch.tensor([[1.1]]), torch.zeros(1, 1, 2),
        )
