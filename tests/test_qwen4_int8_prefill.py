import pytest
import torch

pytest.importorskip("triton")

from training_suite.models.qwen4_int8_prefill import group_routes


def test_grouped_prefill_routes_split_hot_experts_and_mask_unused_tiles():
    # Expert zero has seventeen routes and must span two blocks. Expert one
    # is unused, expert two has one route, and expert three is the sentinel.
    indices = torch.tensor([[3, 2], [0, 3], *([[0, 0]] * 8)])
    permutation, splits, starts, tile_experts = group_routes(indices, experts=3)
    assert splits.tolist() == [0, 17, 17, 18]
    assert starts.tolist() == [0, 2, 2]
    assert tile_experts.tolist() == [0, 0, 2, 3]
    assert permutation[:18].tolist() == [2, *range(4, 20), 1]
    assert permutation[18:].tolist() == [0, 3]
