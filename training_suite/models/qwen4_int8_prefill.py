"""Grouped matrix products for resident Qwen4 expert banks."""

import torch
import triton
import triton.language as tl


_BLOCK_TOKENS = 16
_BLOCK_OUTPUTS = 64


@triton.jit
def _group_projection(
    bank, scales, inputs, sorted_routes, route_bounds, block_bounds, tile_experts, output,
    experts: tl.constexpr, outputs: tl.constexpr, width: tl.constexpr, top_k: tl.constexpr,
    grouped_input: tl.constexpr, quantized: tl.constexpr, block_k: tl.constexpr,
    block_tokens: tl.constexpr, block_outputs: tl.constexpr,
):
    tile = tl.program_id(0)
    expert = tl.load(tile_experts + tile).to(tl.int32)
    if expert < experts:
        block_start = tl.load(block_bounds + expert).to(tl.int32)
        route_start = tl.load(route_bounds + expert).to(tl.int32)
        route_end = tl.load(route_bounds + expert + 1).to(tl.int32)
        row = route_start + (tile - block_start) * block_tokens + tl.arange(0, block_tokens)
        column = tl.program_id(1) * block_outputs + tl.arange(0, block_outputs)
        if grouped_input:
            token = row
        else:
            route = tl.load(sorted_routes + row, row < route_end, other=0).to(tl.int32)
            token = route // top_k
        channel = tl.arange(0, block_k)
        accumulator = tl.full((block_tokens, block_outputs), 0, dtype=tl.float32)
        for group in range(tl.cdiv(width, block_k)):
            k = group * block_k + channel
            activations = tl.load(inputs + token[:, None] * width + k[None, :],
                                  (row[:, None] < route_end) & (k[None, :] < width), other=0)
            output_row = expert * outputs + column
            weight = tl.load(bank + output_row[None, :] * width + k[:, None],
                             (column[None, :] < outputs) & (k[:, None] < width), other=0)
            if quantized:
                scale = tl.load(scales + output_row * (width // block_k) + group, column < outputs, other=0)
                weight = (weight.to(tl.float32) * scale[None, :].to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            accumulator = tl.dot(activations, weight, accumulator)
        tl.store(output + row[:, None] * outputs + column[None, :], accumulator,
                 (row[:, None] < route_end) & (column[None, :] < outputs))


@triton.jit
def _combine_tokens(
    contributions, sorted_position, ordered_slots, top_ids, weights, output,
    width: tl.constexpr, experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1) * block + tl.arange(0, block)
    result = tl.full((block,), 0, tl.bfloat16)
    for step in tl.static_range(top_k):
        slot = tl.load(ordered_slots + token * top_k + step)
        route = token * top_k + slot
        expert = tl.load(top_ids + route)
        valid = (expert >= 0) & (expert < experts)
        row = tl.load(sorted_position + route).to(tl.int32)
        contribution = tl.load(contributions + row * width + channel, valid & (channel < width), other=0)
        scale = tl.load(weights + route, valid, other=0)
        weighted = (contribution.to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16)
        result = (result.to(tl.float32) + weighted.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + token * width + channel, result, channel < width)


def group_routes(top_ids, experts):
    """Build fixed-size launch descriptors without waiting on CUDA counts."""
    ids, permutation = torch.sort(top_ids.flatten(), stable=True)
    splits = torch.searchsorted(ids, torch.arange(experts + 1, device=ids.device))
    counts = splits[1:] - splits[:-1]
    tiles_per_expert = (counts + _BLOCK_TOKENS - 1) // _BLOCK_TOKENS
    ends = tiles_per_expert.cumsum(0)
    # Sum of per-expert ceilings cannot exceed the global floor plus one tile
    # per active expert. Tile IDs beyond the true count map to the sentinel.
    capacity = permutation.numel() // _BLOCK_TOKENS + min(experts, permutation.numel())
    tile_experts = torch.searchsorted(ends, torch.arange(capacity, device=ids.device), right=True)
    return permutation, splits, ends - tiles_per_expert, tile_experts


def _project(bank, scales, inputs, routes, top_k, *, grouped_input):
    experts, outputs, width = bank.shape
    permutation, splits, starts, tile_experts = routes
    shape = (permutation.numel(), outputs)
    # Unknown/sentinel routes have no projected rows. Keep their gate and up
    # entries defined before the activation runs on the whole routed buffer.
    allocate = torch.empty if grouped_input else torch.zeros
    result = allocate(shape, dtype=torch.bfloat16, device=inputs.device)
    block_k = 64 if scales is None else width // scales.shape[-2]
    _group_projection[(tile_experts.numel(), triton.cdiv(outputs, _BLOCK_OUTPUTS))](
        bank, scales, inputs, permutation, splits, starts, tile_experts, result,
        experts, outputs, width, top_k, grouped_input, scales is not None, block_k, _BLOCK_TOKENS, _BLOCK_OUTPUTS,
        num_warps=4,
    )
    return result


def _routed_prefill(experts, hidden, top_ids, top_weights, gate_bank, down_bank):
    hidden = hidden.contiguous()
    top_ids, top_weights = top_ids.contiguous(), top_weights.contiguous()
    tokens, top_k = top_ids.shape
    routes = group_routes(top_ids, experts.num_experts)
    gate, up = _project(*gate_bank, hidden, routes, top_k, grouped_input=False).chunk(2, dim=-1)
    intermediate = (experts.act_fn(gate) * up).contiguous()
    contributions = _project(*down_bank, intermediate, routes, top_k, grouped_input=True)
    permutation = routes[0]
    sorted_position = torch.empty_like(permutation)
    sorted_position.scatter_(0, permutation, torch.arange(permutation.numel(), device=permutation.device))
    order = torch.argsort(top_ids, dim=-1, stable=True)
    output = torch.empty_like(hidden)
    width = output.shape[-1]
    _combine_tokens[(tokens, triton.cdiv(width, 256))](
        contributions, sorted_position, order, top_ids, top_weights, output, width, experts.num_experts, top_k, 256,
    )
    return output


def routed_int8_prefill(experts, hidden, top_ids, top_weights):
    """Run grouped BF16 matmuls with weights reconstructed inside each tile."""
    return _routed_prefill(experts, hidden, top_ids, top_weights,
                           (experts.gate_up_codes, experts.gate_up_scales), (experts.down_codes, experts.down_scales))


def routed_bf16_prefill(experts, hidden, top_ids, top_weights):
    """Run grouped matmuls on the original resident BF16 expert weights."""
    return _routed_prefill(experts, hidden, top_ids, top_weights,
                           (experts.gate_up_proj, None), (experts.down_proj, None))
