"""Fused resident expert projections for a single Qwen4 decode token."""

import torch
import triton
import triton.language as tl


@triton.jit
def _routed_matvec(
    bank, scales, inputs, selected, output,
    rows: tl.constexpr, width: tl.constexpr, experts: tl.constexpr, group_size: tl.constexpr,
    one_input: tl.constexpr, block_rows: tl.constexpr, block_width: tl.constexpr,
):
    slot = tl.program_id(0)
    row = tl.program_id(1) * block_rows + tl.arange(0, block_rows)
    column = tl.arange(0, block_width)
    expert = tl.load(selected + slot)
    valid_expert = (expert >= 0) & (expert < experts)
    index = expert * rows + row
    valid = valid_expert & (row[:, None] < rows) & (column[None, :] < width)
    weight = tl.load(bank + index[:, None] * width + column[None, :], valid, other=0)
    if group_size:
        scale = tl.load(scales + index[:, None] * (width // group_size) + column[None, :] // group_size, valid, other=0)
        # Match the eager quantized path's BF16 scale and weight rounding.
        weight = (weight.to(tl.float32) * scale.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    input_base = 0 if one_input else slot * width
    value = tl.load(inputs + input_base + column, column < width, other=0)
    dot = tl.sum(weight.to(tl.float32) * value[None, :].to(tl.float32), axis=1)
    tl.store(output + slot * rows + row, dot, row < rows)


@triton.jit
def _ordered_weighted_sum(contribution, weights, selected, output, width: tl.constexpr, slots: tl.constexpr,
                          experts: tl.constexpr, block: tl.constexpr):
    column = tl.program_id(0) * block + tl.arange(0, block)
    result = tl.full((block,), 0, tl.bfloat16)
    for slot in tl.static_range(slots):
        value = tl.load(contribution + slot * width + column, column < width, other=0).to(tl.float32)
        weight = tl.load(weights + slot).to(tl.float32)
        expert = tl.load(selected + slot)
        weighted = tl.where((expert >= 0) & (expert < experts), value * weight, 0).to(tl.bfloat16)
        result = (result.to(tl.float32) + weighted.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + column, result, column < width)


def _project(bank, scales, inputs, top_ids, *, one_input):
    experts, rows, width = bank.shape
    group = 0 if scales is None else width // scales.shape[-2]
    block_rows = 4
    result = torch.empty((top_ids.numel(), rows), dtype=torch.bfloat16, device=inputs.device)
    _routed_matvec[(top_ids.numel(), triton.cdiv(rows, block_rows))](
        bank, scales, inputs, top_ids, result, rows, width, experts, group, one_input,
        block_rows=block_rows, block_width=triton.next_power_of_2(width), num_warps=4,
    )
    return result


def _routed_decode(experts, hidden, top_ids, top_weights, gate_bank, down_bank):
    selected, order = torch.sort(top_ids[0], stable=True)
    weights = top_weights[0].gather(0, order)
    gate, up = _project(*gate_bank, hidden.contiguous(), selected, one_input=True).chunk(2, dim=-1)
    intermediate = experts.act_fn(gate) * up
    contributions = _project(*down_bank, intermediate.contiguous(), selected, one_input=False)
    output = torch.empty_like(hidden)
    width = output.shape[-1]
    _ordered_weighted_sum[(triton.cdiv(width, 256),)](
        contributions, weights, selected, output, width, selected.numel(), experts.num_experts, 256,
    )
    return output


def routed_int8_decode(experts, hidden, top_ids, top_weights):
    """Run projections without materializing reconstructed BF16 weight tensors."""
    return _routed_decode(experts, hidden, top_ids, top_weights,
                          (experts.gate_up_codes, experts.gate_up_scales), (experts.down_codes, experts.down_scales))


def routed_bf16_decode(experts, hidden, top_ids, top_weights):
    """Project through the original resident BF16 expert weights."""
    return _routed_decode(experts, hidden, top_ids, top_weights,
                          (experts.gate_up_proj, None), (experts.down_proj, None))
