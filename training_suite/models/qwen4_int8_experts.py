"""Weight-only int8 banks for the frozen Qwen4 expert projections."""

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def quantize_expert_bank(weight, group_size, device):
    """Quantize along each output row, processing bounded groups of experts."""
    if (weight.ndim != 3 or weight.dtype != torch.bfloat16 or group_size <= 0
            or weight.shape[-1] % group_size):
        raise ValueError("expected a BF16 expert bank divisible by its input group size")
    experts, rows, width = weight.shape
    groups = width // group_size
    codes = torch.empty(weight.shape, device=device, dtype=torch.int8)
    scales = torch.empty((experts, rows, groups, 1), device=device, dtype=torch.float32)
    for start in range(0, experts, 8):
        block = weight[start:start + 8].to(device=device, dtype=torch.float32).reshape(-1, rows, groups, group_size)
        limit = block.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(limit > 0, limit / 127, 1)
        quantized = (block / scale).round().clamp(-127, 127).to(torch.int8)
        codes[start:start + 8].copy_(quantized.reshape(-1, rows, width))
        scales[start:start + 8].copy_(scale)
    return codes, scales


class Qwen4Int8Experts(nn.Module):
    """Keep native expert weighting and activation with compressed projection storage."""

    def __init__(self, native, *, group_size=128, device="cuda:0"):
        super().__init__()
        gate, down = native.gate_up_proj, native.down_proj
        if (native.training or gate.requires_grad or down.requires_grad or gate.ndim != 3 or down.ndim != 3
                or gate.shape[0] != native.num_experts or down.shape[0] != native.num_experts
                or gate.shape[-1] != down.shape[-2] or gate.shape[-2] != 2 * down.shape[-1]):
            raise ValueError("int8 storage needs frozen native Qwen4 SwiGLU experts")
        self.num_experts = native.num_experts
        self.act_fn = native.act_fn
        for field, weight in (("gate_up", gate), ("down", down)):
            codes, scales = quantize_expert_bank(weight, group_size or weight.shape[-1], device)
            self.register_buffer(field + "_codes", codes, persistent=False)
            self.register_buffer(field + "_scales", scales, persistent=False)
        self.eval()

    @staticmethod
    def _weight(codes, scales, dtype):
        rows, width = codes.shape
        grouped = codes.reshape(rows, scales.shape[-2], -1)
        return (grouped.to(dtype) * scales.to(dtype)).reshape(rows, width)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.dtype != torch.bfloat16 or hidden_states.device != self.gate_up_codes.device:
            raise ValueError("Qwen4 int8 expert banks require local BF16 activations")
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        active = mask[:-1].any(dim=(1, 2)).nonzero().flatten().tolist()
        output = torch.zeros_like(hidden_states)
        for expert in active:
            slot, token = torch.where(mask[expert])
            gate_up = self._weight(self.gate_up_codes[expert], self.gate_up_scales[expert], hidden_states.dtype)
            down = self._weight(self.down_codes[expert], self.down_scales[expert], hidden_states.dtype)
            gate, up = F.linear(hidden_states[token], gate_up).chunk(2, dim=-1)
            contribution = F.linear(self.act_fn(gate) * up, down)
            output.index_add_(0, token, (contribution * top_k_weights[token, slot, None]).to(output.dtype))
        return output


def prepare_resident_int8_experts(model):
    """Install compressed banks before moving the remaining native weights."""
    if torch.cuda.device_count() != 1 or model.training:
        raise RuntimeError("resident Qwen4 int8 experts require one scoped CUDA device and a frozen model")
    byte_count = 0
    for index in range(model.config.num_hidden_layers):
        path = f"model.layers.{index}.mlp.experts"
        original = model.get_submodule(path)
        if type(original).__name__ != "Qwen4MoeTextExperts":
            raise ValueError(f"unexpected Qwen4 expert module at layer {index}")
        compressed = Qwen4Int8Experts(original)
        model.get_submodule(path.removesuffix(".experts")).experts = compressed
        byte_count += sum(bank.nbytes for bank in compressed.buffers())
    return byte_count
