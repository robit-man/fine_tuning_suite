import importlib
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    return importlib.import_module("audit_prism_horizon_timing")


def ns(milliseconds):
    return milliseconds * 1_000_000


def event(kind, identity, milliseconds):
    return {"type": kind, "id": identity, "name": "safe_math_eval", "monotonic_ns": ns(milliseconds)}


def test_budget_unions_parallel_tool_waits_and_excludes_precommit_work(timing):
    calls = [event("response.tool.call", "a", 115), event("response.tool.call", "b", 120)]
    results = [event("tool.result", "a", 145), event("tool.result", "b", 155)]
    budget = timing.before_final_budget(ns(100), ns(200), ns(90), ns(180), calls, results)
    assert budget == {"commit_to_model_entry_ms": 0, "tool_outstanding_ms": 40,
                      "after_model_entry_to_final_or_cut_ms": 80,
                      "after_model_entry_without_outstanding_tool_ms": 40,
                      "after_final_to_cut_ms": 20, "tools_outstanding_at_final_or_cut": 0}


def test_budget_caps_unfinished_tool_wait_at_observation_end(timing):
    calls = [event("response.tool.call", "a", 150)]
    results = [event("tool.result", "a", 210)]
    budget = timing.before_final_budget(ns(100), ns(200), ns(120), None, calls, results)
    assert budget["commit_to_model_entry_ms"] == 20
    assert budget["tool_outstanding_ms"] == 50
    assert budget["after_model_entry_without_outstanding_tool_ms"] == 30
    assert budget["tools_outstanding_at_final_or_cut"] == 1
    assert timing.before_final_budget(ns(100), ns(200), ns(120), None, calls * 2, results) is None


def test_deadline_budget_uses_expired_turns_and_preserves_missing_trace_count(timing):
    budget = timing.before_final_budget(ns(0), ns(175_000), ns(500), None, [], [])
    row = {"case_error": "Prism did not acknowledge playback", "outcome": "commit_without_visible_response",
           "elapsed_ms": {"commit_to_observation_end": 175_000}, "before_final_budget": budget}
    report = timing.deadline_budget([row, {**row, "before_final_budget": None},
        {**row, "elapsed_ms": {"commit_to_observation_end": 50_000}},
        {**row, "outcome": "completed_playback"}], 175)
    assert report["expired_turns"] == 2
    assert report["turns_with_budget"] == 1
    assert report["pooled_fraction_with_tool_outstanding"] == 0


def test_decode_round_report_links_session_and_preserves_censored_boundaries(timing):
    decode = importlib.import_module("audit_prism_decode_rounds")
    turn = {"session": "a", "generation": 1, "commit_ns": ns(105), "observation_end_ns": ns(170)}
    base = {"type": "trace.turn.decode", "session": "a", "generation": 1, "round": 0,
            "pack_started_ns": ns(100), "prefill_started_ns": ns(110), "first_token_ns": ns(130),
            "reasoning_closed_ns": ns(140), "decode_finished_ns": ns(150),
            "prompt_tokens": 4000, "generated_tokens": 100, "reasoning_tokens": 30, "stop_reason": "eos"}
    cancelled = {**base, "round": 1, "pack_started_ns": ns(155), "prefill_started_ns": ns(158),
                 "first_token_ns": None, "reasoning_closed_ns": None, "decode_finished_ns": ns(180),
                 "generated_tokens": 0, "reasoning_tokens": 0, "stop_reason": "cancelled"}
    logs = [base, cancelled, {**cancelled, "pack_started_ns": ns(171), "prefill_started_ns": ns(175), "round": 2},
            {**base, "session": "b"}]
    encoded = [json.dumps(row).encode() for row in logs]
    report = decode.link_rounds([turn], encoded)
    assert (report["linked_rounds"], report["rounds_started_after_observation"],
            report["rounds_without_committed_turn"]) == (2, 1, 1)
    linked, = report["turns"]
    assert linked["first_round_started_before_commit"] is True
    full, partial = linked["native_rounds"]
    assert full["prefill_to_first_token"] == {"observed_ms": 20, "boundary_observed": True}
    assert full["native_thinking_after_first_token"] == {"observed_ms": 10, "boundary_observed": True}
    assert full["decode_after_reasoning"] == {"observed_ms": 10, "boundary_observed": True}
    assert partial["prefill_to_first_token"] == {"observed_ms": 12, "boundary_observed": False}
    assert partial["finished_after_capture"] is True

    still_thinking = {**cancelled, "first_token_ns": ns(160), "reasoning_tokens": 15}
    censored = decode.round_stages(still_thinking, turn["observation_end_ns"])
    assert censored["native_thinking_after_first_token"] == {"observed_ms": 10, "boundary_observed": False}
    assert censored["decode_after_reasoning"]["observed_ms"] is None
    with pytest.raises(ValueError, match="duplicate native round"):
        decode.link_rounds([turn], [*encoded, encoded[0]])
