import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from training_suite.training.sophon_voice.terminal_readiness import (
    DURATION_FEATURES,
    FEATURES,
    TerminalReadiness,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from audit_opening_breath import digest
from fit_terminal_readiness import emitted_codes, fit_duration, terminal_frames


class Tokens:
    pieces: ClassVar = {1: "Go", 2: " away", 3: ".", 4: "<|im_end|>", 5: "[event]"}

    def id_to_token(self, i):
        return self.pieces[i]

    def decode(self, ids, *, skip_special_tokens):
        return "".join(self.pieces[i] for i in ids)


def gate_for(weights, strength=1, cutoff=-100, *, duration=False):
    state = SimpleNamespace(
        pos=torch.tensor([0]), cur=torch.tensor([0]), n=torch.tensor([4]), Smax=16, fprev=torch.zeros(1, 8)
    )
    fit = {"model": {"features": list(FEATURES), "width": 8, "weights": weights, "bias": 0.0, "cutoff": cutoff}}
    if duration:
        fit["model"].update(features=list(DURATION_FEATURES), objective="remaining_time")
    gate = TerminalReadiness(state, fit, Tokens(), 5, strength)
    gate.load_tokens([1, 2, 3, 4])
    return state, gate


def test_protect_cue_partial_input_and_fresh_turn():
    s, g = gate_for([0.0] * 5)
    scores = torch.tensor([[2.0, 0.0, -1.0]])
    for ids, position, count, cursor in [
        ([1, 2, 3, 4], 3, 4, 0),
        ([1, 2, 3, 4], 0, 4, 1),
        ([1, 2, 3, 4], 2, 4000, 1),
        ([1, 2, 3, 5, 4], 3, 5, 1),
        ([1, 2, 5, 3, 4], 3, 5, 2),
        ([1, 2, 3, 4], 3, 4, 3),
    ]:
        g.load_tokens(ids)
        s.pos.fill_(position)
        s.n.fill_(count)
        s.cur.fill_(cursor)
        assert torch.equal(g(None, None, scores), scores) and not g.applied.item()
    s.cur.fill_(1)
    assert not torch.equal(g(None, None, scores), scores)
    s.pos.zero_()
    assert torch.equal(g(None, None, scores), scores)
    assert g.age.item() == 1 and g.dwell.item() == 0


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("duration", [True, False])
def test_streaming_graph_uses_same_completed_frames_as_fit(strength, duration, tmp_path):
    weights = [0.5, 0.75, 0.1, 0.3, -0.2]
    state, gate = gate_for(weights, strength, duration=duration)
    cursor = [0, 0, 1, 1, 1, 1, 2, 2, 3]
    frames = torch.randn(len(cursor), 8, generator=torch.Generator().manual_seed(42))
    path = tmp_path / "input.safetensors"
    save_file({"frames": frames}, path)
    row = {
        "latent_sha256": digest(path),
        "replay_samples": emitted_codes(len(cursor)) * 960,
        "text_alignment": {"token_ids": [1, 2, 3, 4], "pre_step_cursors": cursor},
    }
    ticks, matrix, eligible, _ = terminal_frames(row, path, (2,), linear_time=duration)
    assert len(ticks) == 6 and eligible.all()
    clock = np.asarray if duration else np.log1p
    assert np.allclose(matrix[:, 0], clock(np.arange(6)))
    assert np.allclose(matrix[:, 1], clock([0, 1, 2, 3, 0, 1]))
    assert np.array_equal(matrix[:, 2], [0, 0, 0, 0, 1, 1])
    prediction = torch.tensor(matrix, dtype=torch.float32) @ torch.tensor(weights)
    for _ in range(2):
        for i, pos in enumerate(cursor):
            state.pos.fill_(i)
            state.cur.fill_(pos)
            state.fprev.copy_(frames[i - 1][None])
            logits = torch.tensor([[1.0, -0.2, 2.0]])
            output = gate(None, None, logits)
            if pos in (1, 2) and strength:
                amount = prediction[i - 2].sigmoid() * strength
                p = logits.softmax(-1)
                torch.testing.assert_close(output.softmax(-1)[0, 0], p[0, 0] * (1 - amount))
                assert gate.applied.item()
            else:
                assert torch.equal(output, logits)
    row["replay_samples"] += 960
    with pytest.raises(ValueError, match="clock"):
        terminal_frames(row, path, (2,))


def test_signed_duration_fit_tracks_a_known_deadline_and_rejects_missing_targets():
    age = np.arange(40)
    ticks = np.array([emitted_codes(int(i)) * 0.04 for i in age])
    row = SimpleNamespace(features=age[:, None], ticks=ticks, deadline=ticks[12])
    weights, bias = fit_duration([row])
    steps = row.features @ weights + bias
    assert steps[11] < 0 < steps[13]
    assert steps[30] - steps[10] == pytest.approx(20, abs=0.6)
    row.deadline = ticks[-1] + 1
    with pytest.raises(ValueError, match="both sides"):
        fit_duration([row])


def test_timing_comparison_counts_stalls_even_without_word_support():
    from score_terminal_readiness import compare

    def case(name, stock, candidate, hold, terminal=None):
        return {
            "id": name,
            "exact_original": True,
            "terminal_cue": terminal,
            "stock": {"active_s": stock, "max_dwell": 1},
            "candidate": {"active_s": candidate, "max_dwell": hold},
        }

    plan = {"max_unmarked_activity_s": 0.50, "max_added_activity_s": 0.2, "stall_frames": 20}
    rows = [
        case("lost", 0.4, None, 20),
        case("added", 0.1, 0.30, 2),
        case("long", 0.8, 0.51, 4),
        case("unscored", None, None, 3),
        case("intentional", 2.0, 2.0, 20, "sigh"),
    ]
    result = compare(rows, plan)
    assert result["plain"] == 4 and result["paired"] == 2
    assert result["candidate"]["stalls"] == ["lost"]
    assert result["candidate"]["long"] == ["long"]
    assert result["lost"] == ["lost"] and result["increased"] == ["added"]
    assert not result["gates"]["no_new_activity"]
    assert result["candidate"]["paired_active_s"] == pytest.approx(0.81)
    with pytest.raises(ValueError, match="intentional"):
        compare(rows[:-1], plan)
