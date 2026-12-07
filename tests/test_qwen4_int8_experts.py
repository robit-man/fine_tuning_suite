import torch
from torch import nn

from training_suite.models.qwen4_int8_experts import Qwen4Int8Experts, quantize_expert_bank


def test_group_quantization_preserves_signed_extrema_and_zero_groups():
    weight = torch.tensor([[[0, 0, -127, 127], [0, 0, -63, 63]]], dtype=torch.bfloat16)
    codes, scales = quantize_expert_bank(weight, 2, "cpu")
    assert codes.dtype == torch.int8
    assert tuple(scales.shape) == (1, 2, 2, 1)
    assert torch.isfinite(scales).all()
    assert torch.equal(Qwen4Int8Experts._weight(codes[0], scales[0], weight.dtype), weight[0])


def test_quantized_experts_apply_native_routing_and_skip_the_sentinel():
    class FixtureExperts(nn.Module):
        num_experts = 2

        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.ones((2, 2, 2), dtype=torch.bfloat16), requires_grad=False)
            self.down_proj = nn.Parameter(torch.tensor([[[1], [1]], [[2], [2]]], dtype=torch.bfloat16),
                                          requires_grad=False)
            self.act_fn = nn.Identity()

    module = Qwen4Int8Experts(FixtureExperts().eval(), group_size=1, device="cpu")
    inputs = torch.ones((3, 2), dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0], [1, 2], [2, 2]])
    weights = torch.tensor([[.5, .5], [.25, .75], [1, 0]], dtype=torch.bfloat16)
    expected = torch.tensor([[6, 6], [2, 2], [0, 0]], dtype=torch.bfloat16)
    assert torch.equal(module(inputs, ids, weights), expected)
